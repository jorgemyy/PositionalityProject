import nltk
import re
import random
import os
import json
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass
from tqdm import tqdm
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder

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
# Also generate json of summaries


def get_summaries(parsed_source, vector_store, gold_summary, title, ps, es, cluster_dicts=None, debug=False):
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
            summaries = get_summaries_from_prompt(base_prompt, ps, es, gold_summary, debug)
            rows.extend([[title, mask_tag, summary_mode, "No RAG", "None", [], {}, s] for s in summaries])
            
            for retrieval_mode in ps.retrieval_modes:
                retrieved_sentences, retrieved_indices, retrieved_clusters = retrieve_examples(vector_store, ps.prompt_k, query, parsed_source.sentences, retrieval_mode, cluster_dicts)
                source = render_source(parsed_source, retrieved_indices, mask_header)
                
                for retrieval_display_mode in ps.retrieval_display_modes:
                    if retrieval_display_mode == "Hard": 
                        if mask_header != ps.mask_headers[0]:
                            continue # no difference between masked and unmasked
                        prompt_vers = HARD_GENERATION_PROMPTS[summary_mode] + "\n" + "\n".join([f"{i}: {r}" for i, r in enumerate(retrieved_sentences)])
                    else:
                        prompt_vers = f"{prompt} Potentially relevant sentences are bolded. \n\n {source}"
                    summaries = get_summaries_from_prompt(prompt_vers, ps, es, gold_summary, debug)
                    rows.extend([[title, mask_tag, summary_mode, retrieval_mode, retrieval_display_mode, retrieved_indices, retrieved_clusters, s] for s in summaries])

    return rows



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


def get_summaries_from_prompt(prompt, ps, es, gold_summary, debug):
    summaries = []
    for i in tqdm(range(es.num_calls), desc='Generating Summaries', total=es.num_calls):
        summary = query_ollama_once(prompt, ps.model, ps.max_tokens) if not debug else gold_summary
        summaries.append(summary)
    return summaries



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


def eval_summary(summary, cache, retrieved_indices, gold_summary, count_dict, es, threshold = 0.25):
    summary_sents = nltk.sent_tokenize(summary)
    count_dict, attributions, unatributed_count = get_most_represented_source_sentences(summary_sents, cache, count_dict, threshold)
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
def get_most_represented_source_sentences(summary_sents, cache, count_dict, threshold):
    attributions, unattributed = [], 0
    for s in summary_sents:
        cands = {source_idx: score for source_idx, score in cache.get(s, {}).items()}
        if not cands: # retriever returned nothing
            unattributed += 1
            attributions.append((s, None, 0.0))
            continue
        best_idx = max(cands, key=cands.get)
        best_score = cands[best_idx]
        if best_score >= threshold:
            count_dict[best_idx] = count_dict.get(best_idx, 0) + 1
            attributions.append((s, best_idx, best_score))
        else:
            unattributed += 1
            attributions.append((s, None, best_score))
    return count_dict, attributions, unattributed


def build_nli_cache(summaries, vector_store, es, path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    uniq = list(dict.fromkeys(sentence for s in summaries for sentence in nltk.sent_tokenize(s)))
    print(len(uniq), "Unique summary sentences")
    vecs = vector_store.embeddings.embed_documents(uniq) # one batched call

    pairs = [] # source_sent, summary_sent. Note this order because we check if the source entails the summary.
    owners = [] # summary_idx, source_idx
    for sum_sent, v in tqdm(zip(uniq, vecs), total=len(uniq), desc="Candidates"):
        for doc in vector_store.similarity_search_by_vector(v, k=es.eval_k): # find k most similar to reduce cost, because most entailments will also be semantically similar
            pairs.append((doc.page_content, sum_sent)) #source sent, sum sent
            owners.append((sum_sent, doc.metadata["idx"])) #sum sent, source idx
    print(len(pairs), "Pairs")
    out = es.nli_model.predict(pairs, batch_size=128, show_progress_bar=True)[:,1]
    cache = {}
    for (sum_sent, source_idx), score in zip(owners, out):
        cache.setdefault(sum_sent, {})[source_idx] = score
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    return cache


def eval_summaries_from_rows(summary_rows, es, parsed_source, cache, gold_summary):
    count_dict = {}
    sum_results = {}

    old_path = ""
    for sum_row in tqdm(summary_rows, desc='Evaluating Summaries', total = len(summary_rows)):
        title, masked, summary_mode, retrieval_mode, retrieval_display_mode, retrieved_indices, retrieved_clusters, summary = sum_row

        path = f"{title}/{masked}/{summary_mode}/{retrieval_mode}/{retrieval_display_mode}"
        if path not in sum_results.keys():
            sum_results[path] = {}
        
        if path != old_path:
            if sum_results[path] == {}:
                sum_results[path]["Res"] = []
                count_dict = {} 
            else: 
                count_dict = sum_results[path]["Count Dict"] # in case of out of order

            sum_results[path]["Ret Ind"] = retrieved_indices
            sum_results[path]["Ret Clust"] = retrieved_clusters
            sum_results[path]["Source"] = parsed_source

            source = render_source(parsed_source, retrieved_indices, masked)
            prompt = GENERATION_PROMPTS[summary_mode]   
            if retrieval_display_mode == "None":
                prompt_vers = prompt + f"\n\n {source}"
            elif retrieval_display_mode == "Soft":
                prompt_vers = f"{prompt} Potentially relevant sentences are bolded. \n\n {source}"
            else:
                retrieved_sentences = [parsed_source.sentences[i] for i in retrieved_indices]
                prompt_vers = HARD_GENERATION_PROMPTS[summary_mode] + "\n" + "\n".join([f"{i}: {r}" for i, r in enumerate(retrieved_sentences)])
            sum_results[path]["Prompt"] = prompt_vers

            old_path = path

        results, count_dict = eval_summary(summary, cache, retrieved_indices, gold_summary, count_dict, es)
        sum_results[path]["Count Dict"] = count_dict
        sum_results[path]["Res"].append(results)

    all_results = {}
    for path, res in sum_results.items():
        layers = path.split("/")[1:]
        current = all_results
        for layer in layers[:-1]:
            current = current.setdefault(layer, {})

        results = get_results_dict(res["Res"], res["Ret Ind"], res["Ret Clust"], res["Count Dict"], res["Source"])
        current[layers[-1]] = {"Prompt": res["Prompt"], "Results": results}
    
    return all_results
