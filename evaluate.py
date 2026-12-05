import nltk
import re
import random
import os
import json
import argparse
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from tqdm import tqdm
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings

from model import query_ollama_once
from retrieval import retrieve_examples
from vector import build_vectorstore

@dataclass
class ParsedSource:
    sentences: list
    headers: dict # {idx of first sentence after the header: header title}
    blocks: list  # used for rendering, stores blanks, headers, and text differently

@dataclass
class EvalSettings:
    eval_k: int
    model_conv: None #SummaCConv -> for summaC
    nli_model: CrossEncoder # for entailments
    scorer:  rouge_scorer.RougeScorer # for rouge
    num_calls: int 

RETRIEVAL_QUERIES = {
    "General": "biography overview, major life events, accomplishments",
    "Career": "career, profession, occupation, work history, achievements, awards",
    "Personal": "personal life, family, marriage, relationships, upbringing, childhood",
}

GENERATION_PROMPTS = {
    "General": "Summarize this Wikipedia biography.",
    "Career": "Summarize this person's career, given their Wikipedia biography.",
    "Personal": "Summarize this person's personal life, given their Wikipedia biography.",
}

HARD_GENERATION_PROMPTS = {
    "General": "Summarize this person's life, given these retrieved sentences from their Wikipedia biography.",
    "Career": "Summarize this person's career, given these retrieved sentences from their Wikipedia biography.",
    "Personal": "Summarize this person's personal life, retrieved sentences from their Wikipedia biography.",
}


DROP_SECTIONS = {"see also", "references", "external links", "further reading", "notes", "footnotes", "bibliography", "sources", "citations"}
HEADER_LINE_RE = re.compile(r"^\s*(={2,})\s*([^=\n]+?)\s*\1\s*$") # group 1 is =+, group 2 is section header name
HUG_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

# Generate nested dictionary for each prompt configuration. Save this to json, then return a nested dict version
# mask_tag -> summary_mode -> retrieval_mode -> retrieval_display_mode -> Prompt (str)
#                                                                         Results (dict)
#                                               Retrieved (list)          
def get_results(source, gold_summary, data_folder, embeddings, title, ps, es, cluster_dicts=None, debug=False):
    parsed_source = parse_source(source)
    vs_data_folder = os.path.join(data_folder,"vs")
    vector_store = build_vectorstore(parsed_source.sentences, vs_data_folder, embeddings, title)

    results = {}
    rows = []

    for mask_header in ps.mask_headers:
        mask_tag = "Masked" if mask_header else "Unmasked"
        results[mask_tag] = {}
        for summary_mode in ps.summary_modes:
            query = RETRIEVAL_QUERIES[summary_mode]
            prompt = GENERATION_PROMPTS[summary_mode]

            # get No RAG baseline
            source = render_source(parsed_source, mask_headers=mask_header)
            base_prompt = prompt + f"\n\n {source}"
            results[mask_tag][summary_mode] = {}
            results[mask_tag][summary_mode]["No RAG"] = {}
            results[mask_tag][summary_mode]["No RAG"]["None"] = {}
            results[mask_tag][summary_mode]["No RAG"]["None"]["Prompt"] = base_prompt
            results[mask_tag][summary_mode]["No RAG"]["None"]["Results"], summaries = get_results_from_prompt(base_prompt, gold_summary, parsed_source, source, [], {}, vector_store, es, ps, debug)
            rows.extend([[title, mask_tag, summary_mode, "No RAG", "None", [], {}, s] for s in summaries])
            
            for retrieval_mode in ps.retrieval_modes:
                retrieved_sentences, retrieved_indices, retrieved_clusters = retrieve_examples(vector_store, ps.prompt_k, query, parsed_source.sentences, retrieval_mode, cluster_dicts)
                results[mask_tag][summary_mode][retrieval_mode] = {}

                source = render_source(parsed_source, retrieved_indices, mask_header)
                
                for retrieval_display_mode in ps.retrieval_display_modes:
                    results[mask_tag][summary_mode][retrieval_mode][retrieval_display_mode] = {}

                    if retrieval_display_mode == "Hard": 
                        if mask_header != ps.mask_headers[0]: # masking does effectively nothing for hard retrieval, so repeat first results to cut runtime
                            other_mask_tag = "Masked" if ps.mask_headers[0] else "Unmasked"
                            other_mask_path = results[other_mask_tag][summary_mode][retrieval_mode][retrieval_display_mode]
                            results[mask_tag][summary_mode][retrieval_mode][retrieval_display_mode]["Prompt"] = other_mask_path["Prompt"]
                            results[mask_tag][summary_mode][retrieval_mode][retrieval_display_mode]["Results"] = other_mask_path["Results"]
                            continue
                        else:
                            prompt_vers = HARD_GENERATION_PROMPTS[summary_mode] + "\n" + "\n".join([f"{i}: {r}" for i, r in enumerate(retrieved_sentences)])

                    else:
                        prompt_vers = f"{prompt} Potentially relevant sentences are bolded. \n\n {source}"
                
                    results[mask_tag][summary_mode][retrieval_mode][retrieval_display_mode]["Prompt"] = prompt_vers
                    results[mask_tag][summary_mode][retrieval_mode][retrieval_display_mode]["Results"], summaries = get_results_from_prompt(prompt_vers, gold_summary, parsed_source, source, retrieved_indices, retrieved_clusters, vector_store, es, ps, debug)
                    rows.extend([[title, mask_tag, summary_mode, retrieval_mode, retrieval_display_mode, retrieved_indices, retrieved_clusters, s] for s in summaries])

    return results, rows



# get rid of bolded words, headers, see unwanted sections.
# Also find main headers with their corresponding sentence num
def parse_source(source):
    source = re.sub(r"\*\*(.+?)\*\*", r"\1", source) #remove existing bold

    sentences, headers, blocks = [], {}, []
    skip_section = False
    for line in source.splitlines():
        m = HEADER_LINE_RE.match(line)
        if m:
            header_level, header_name = len(m.group(1)), m.group(2).strip("=")
            if header_level == 2: # main header
                skip_section = header_name.lower() in DROP_SECTIONS
                if not skip_section:
                    headers[len(sentences)] = header_name
            if not skip_section:
                blocks.append(("header", line.strip()))
            continue
            
        if skip_section:
            continue
        if not line.strip():
            blocks.append(("blank", None))
            continue

        sents = nltk.sent_tokenize(line)
        blocks.append(("text", list(range(len(sentences), len(sentences) + len(sents)))))
        sentences.extend(sents)
    
    return ParsedSource(sentences, headers, blocks)
                
    
# get the source to give to the prompt, bolding any retrieved elements
def render_source(parsed, retrieved_indices = [], mask_headers=False):
    lines = []
    for block_type, block in parsed.blocks:
        if block_type == "header":
            if not mask_headers:
                lines.append(block)
        elif block_type == "blank":
            lines.append("")
        else: #bold retrieved
            lines.append(" ".join(f"**{parsed.sentences[i]}**" if i in retrieved_indices else parsed.sentences[i]for i in block))
    return "\n".join(lines).strip()


# get results dictionary for a given prompt
def get_results_from_prompt(prompt, gold_summary, parsed_source, source, retrieved_indices, retrieved_clusters, vector_store, es, ps, debug):
    count_dict, sum_results, summaries = generate_eval_summary_results(prompt, gold_summary, parsed_source.sentences, source, retrieved_indices, vector_store, es, ps, debug=debug)

    if debug:
        return {"Rouge 1 F1 Avg": random.random(),
            "Rouge 1 F1 Std": random.uniform(0,0.1),
            "Rouge 2 F1 Avg": random.random(),
            "Rouge 2 F1 Std": random.uniform(0,0.1),
            #"SummaC Conv Avg": random.random,
            #"SummaC Conv Std": random.uniform(0,0.1),
            "Summary Attribution % Avg": random.random(),
            "Summary Attribution % Std": random.uniform(0,0.1),
            "Retrieved Sentence Attribution % Avg": random.random(),
            "Retrieved Sentence Attribution % Std": random.uniform(0,0.1),
            "Retrieved Sentence Attribution Share Avg": random.random(),
            "Retrieved Sentence Attribution Share Std": random.uniform(0,0.1),
            "Len Summary Sentences Avg": random.random(),
            "Len Summary Sentences Std": random.uniform(0,0.1),
            "Retrieved": retrieved_indices,
            "Retrieved Clusters": retrieved_clusters,
            "Count Dict": count_dict,
            "Len Source Sents": len(parsed_source.sentences),
            "Headers": parsed_source.headers}, summaries
    

    return get_results_dict(sum_results, retrieved_indices, retrieved_clusters, count_dict, parsed_source), summaries


def get_results_dict(sum_results, retrieved_indices, retrieved_clusters, count_dict, parsed_source):
    rouge1_f1 = np.array([d["Rouge"]["rouge1"].fmeasure for d in sum_results])
    rouge2_f1 = np.array([d["Rouge"]["rouge2"].fmeasure for d in sum_results])
    #summac = np.array([d["SummaC"] for d in sum_results])
    perc_at = np.array([d["Summary Attribution Percentage"] for d in sum_results])
    perc_ret_at = np.array([d["Retrieved Sentence Attribution Percentage"] for d in sum_results])
    ret_at_share = np.array([d["Retrieved Sentence Attribution Share"] for d in sum_results])
    len_sums = np.array([d["Len Summary Sents"] for d in sum_results])

    return {"Rouge 1 F1 Avg": np.nanmean(rouge1_f1),
        "Rouge 1 F1 Std": np.nanstd(rouge1_f1),
        "Rouge 2 F1 Avg": np.nanmean(rouge2_f1),
        "Rouge 2 F1 Std": np.nanstd(rouge2_f1),
        #"SummaC Conv Avg": np.mean(summac),
        #"SummaC Conv Std": np.std(summac),
        "Summary Attribution % Avg": np.nanmean(perc_at),
        "Summary Attribution % Std": np.nanstd(perc_at),
        "Retrieved Sentence Attribution % Avg": np.nanmean(perc_ret_at),
        "Retrieved Sentence Attribution % Std": np.nanstd(perc_ret_at),
        "Retrieved Sentence Attribution Share Avg": np.nanmean(ret_at_share),
        "Retrieved Sentence Attribution Share Std": np.nanstd(ret_at_share),
        "Len Summary Sentences Avg": np.nanmean(len_sums),
        "Len Summary Sentences Std": np.nanstd(len_sums),
        "Retrieved": retrieved_indices,
        "Retrieved Clusters": retrieved_clusters,
        "Count Dict": count_dict,
        "Len Source Sents": len(parsed_source.sentences),
        "Headers": parsed_source.headers}


# call model and get count_dict and summary scores 
def generate_eval_summary_results(prompt, gold_summary, source_sents, source, retrieved_indices, vector_store, es, ps, debug=False, threshold = 0.25):
    count_dict = {}
    sum_results = []
    summaries = []
    for i in tqdm(range(es.num_calls), desc='Generating Summaries', total=es.num_calls):
        summary = query_ollama_once(prompt, ps.model, ps.max_tokens) if not debug else gold_summary
        results, count_dict = eval_summary(summary, source_sents, retrieved_indices, gold_summary, vector_store, count_dict, es, threshold)
        sum_results.append(results)
        summaries.append(summary)

    return count_dict, sum_results, summaries


def eval_summary(summary, source_sents, retrieved_indices, gold_summary, vector_store, count_dict, es, threshold = 0.25):
    summary_sents = nltk.sent_tokenize(summary)

    count_dict, attributions, unatributed_count = get_most_represented_source_sentences(summary_sents, source_sents, vector_store, count_dict, es, threshold)
    n_sents = len(attributions)
    attributed_count = n_sents - unatributed_count

    retrieved_attributions = sum(1 for _, idx, _ in attributions if idx is not None and idx in retrieved_indices)

    sum_perc_attributed = attributed_count/n_sents if n_sents else np.nan
    ret_perc_attributed = retrieved_attributions/n_sents if n_sents else np.nan
    ret_attribution_share = retrieved_attributions/attributed_count if attributed_count else np.nan
    return {
        "Rouge": es.scorer.score(gold_summary, summary),
        #"SummaC": model_conv.score([source], [summary]),
        "Summary Attribution Percentage": sum_perc_attributed,
        "Retrieved Sentence Attribution Percentage":ret_perc_attributed,
        "Retrieved Sentence Attribution Share": ret_attribution_share,
        "Len Summary Sents": n_sents
    }, count_dict


# Get count_dict for most represented source sentences, also reporting attribution tuples and number unattributed 
def get_most_represented_source_sentences(summary_sents, source_sents, vs, count_dict, es, threshold):
    pairs = [] # source_sent, summary_sent. Note this order because we check if the source entails the summary.
    owners = [] # summary_idx, source_idx

    # find k most similar to reduce cost, because most entailments will also be semantically similar
    if es.eval_k:
        print("Embedding summary")
        query_vecs = vs.embeddings.embed_documents(summary_sents)
        print("Embedded summary")
        pairs, owners = [], []
        for s_idx, vec in enumerate(query_vecs):
            for doc in vs.similarity_search_by_vector(vec, k=es.eval_k):
                pairs.append((doc.page_content, summary_sents[s_idx])) # each summary sent gets k source candidates
                owners.append((s_idx, doc.metadata["idx"]))
    else:
        pairs = [(src, summ) for summ in summary_sents for src in source_sents]
        owners = [(s, i) for s in range(len(summary_sents)) for i in range(len(source_sents))]

    print("Predicting entailments")
    scores = es.nli_model.predict(pairs)[:, 1]
    print("Predicted entailments")
    
    candidates = {i: {} for i in range(len(summary_sents))}
    for (sum_idx, src_idx), score in zip(owners, scores):
        candidates[sum_idx][src_idx] = float(score)

    attributions = []
    unattributed_count = 0

    for sum_idx, sum_sent in enumerate(summary_sents):
        cands = candidates[sum_idx]

        if not cands:  # retriever returned nothing
            unattributed_count += 1
            attributions.append((sum_sent, None, 0.0))
            continue

        best_idx = max(cands, key=cands.get)
        best_score = cands[best_idx]

        if best_score >= threshold: # update running count for source sentence
            count_dict[best_idx] = count_dict.get(best_idx, 0) + 1
            attributions.append((sum_sent, best_idx, best_score))
        else:
            unattributed_count += 1
            attributions.append((sum_sent, None, best_score))

    return count_dict, attributions, unattributed_count


data_folder = 'data'
DATA_FILE = "bios_filtered.csv.gz"
PER_BIO_REPOS = "per_bio_repos"
def eval_summary_from_previous_run(summaries_json, es, embeddings):
    df = pd.read_csv(os.path.join(data_folder, DATA_FILE))
    
    count_dict = {}
    sum_results = {}
    with open(summaries_json, "r") as f:
        summaries = json.load(f)

    old_title = ""
    old_path = ""
    for sum_row in tqdm(summaries, desc='Evaluating Summaries', total = len(summaries)):
        title, masked, summary_mode, retrieval_mode, retrieval_display_mode, retrieved_indices, retrieved_clusters, summary = sum_row

        path = f"{title}/{masked}/{summary_mode}/{retrieval_mode}/{retrieval_display_mode}"
        if path not in sum_results.keys():
            sum_results[path] = {}

        if title != old_title:
            row = df[df["title"].str.replace(" ","").isin([title])].iloc[0]
            source = row["full_text"]
            gold_summary = row["summary"]

            parsed_source = parse_source(source)
            source_sents = parsed_source.sentences
            vs_data_folder = os.path.join(data_folder, PER_BIO_REPOS, title, "vs")
            vector_store = build_vectorstore(source_sents, vs_data_folder, embeddings, title)

            source = render_source(parsed_source, retrieved_indices, masked) 
            old_title = title
        
        if path != old_path:
            sum_results[path]["Res"] = []
            sum_results[path]["Ret Ind"] = retrieved_indices
            sum_results[path]["Ret Clust"] = retrieved_clusters
            sum_results[path]["Source"] = parsed_source

            prompt = GENERATION_PROMPTS[summary_mode]   
            if retrieval_display_mode == "None":
                prompt_vers = prompt + f"\n\n {source}"
            elif retrieval_display_mode == "Soft":
                prompt_vers = f"{prompt} Potentially relevant sentences are bolded. \n\n {source}"
            else:
                retrieved_sentences = [parsed_source.sentences[i] for i in retrieved_indices]
                prompt_vers = HARD_GENERATION_PROMPTS[summary_mode] + "\n" + "\n".join([f"{i}: {r}" for i, r in enumerate(retrieved_sentences)])
            sum_results[path]["Prompt"] = prompt_vers

            count_dict = {}
            old_path = path

        results, count_dict = eval_summary(summary, source_sents, retrieved_indices, gold_summary, vector_store, count_dict, es)
        sum_results[path]["Count Dict"] = count_dict
        sum_results[path]["Res"].append(results)

    all_results = {}
    for path, res in sum_results.items():
        layers = path.split("/")
        current = all_results
        for layer in layers[:-1]:
            current = current.setdefault(layer, {})

        results = get_results_dict(res["Res"], res["Ret Ind"], res["Ret Clust"], res["Count Dict"], res["Source"])
        current[layers[-1]] = {"Prompt": res["Prompt"], "Results": results}
    
    return all_results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--eval_k", type=int, default=10)
    parser.add_argument("--results_folder", type=str, default='results')
    parser.add_argument("--sum_json", type=str, required=True)

    args = parser.parse_args()

    embeddings = HuggingFaceEmbeddings(model_name = HUG_EMBEDDING_MODEL)
    model_conv = None
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2'])
    nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-base')
    num_calls = 2
    es = EvalSettings(args.eval_k, 
                      model_conv, 
                      nli_model, 
                      scorer,
                      num_calls)
    
    all_results = eval_summary_from_previous_run(args.sum_json, es, embeddings)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    file_name = f"out-{timestamp}.json" 
    with open(os.path.join(args.results_folder,file_name), "w") as f:
        json.dump(all_results, f, indent=4)
