import nltk
import re
import random
import os
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm

from model import query_ollama_once
from retrieval import retrieve_examples
from vector import build_vectorstore

@dataclass
class ParsedSource:
    sentences: list
    headers: dict # {idx of first sentence after the header: header title}
    blocks: list  # used for rendering, stores blanks, headers, and text differently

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
            rows.extend([[title, mask_tag, summary_mode, "No RAG", "None", s] for s in summaries])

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
                    rows.extend([[title, mask_tag, summary_mode, retrieval_mode, retrieval_display_mode, s] for s in summaries])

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
    rouge1_f1 = np.array([d["Rouge"]["rouge1"].fmeasure for d in sum_results])
    rouge2_f1 = np.array([d["Rouge"]["rouge2"].fmeasure for d in sum_results])
    #summac = np.array([d["SummaC"] for d in sum_results])
    perc_at = np.array([d["Summary Attribution Percentage"] for d in sum_results])
    perc_ret_at = np.array([d["Retrieved Sentence Attribution Percentage"] for d in sum_results])
    ret_at_share = np.array([d["Retrieved Sentence Attribution Share"] for d in sum_results])
    len_sums = np.array([d["Len Summary Sents"] for d in sum_results])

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
    

    return {"Rouge 1 F1 Avg": np.mean(rouge1_f1),
            "Rouge 1 F1 Std": np.std(rouge1_f1),
            "Rouge 2 F1 Avg": np.mean(rouge2_f1),
            "Rouge 2 F1 Std": np.std(rouge2_f1),
            #"SummaC Conv Avg": np.mean(summac),
            #"SummaC Conv Std": np.std(summac),
            "Summary Attribution % Avg": np.mean(perc_at),
            "Summary Attribution % Std": np.std(perc_at),
            "Retrieved Sentence Attribution % Avg": np.mean(perc_ret_at),
            "Retrieved Sentence Attribution % Std": np.std(perc_ret_at),
            "Retrieved Sentence Attribution Share Avg": np.mean(ret_at_share),
            "Retrieved Sentence Attribution Share Std": np.std(ret_at_share),
            "Len Summary Sentences Avg": np.mean(len_sums),
            "Len Summary Sentences Std": np.std(len_sums),
            "Retrieved": retrieved_indices,
            "Retrieved Clusters": retrieved_clusters,
            "Count Dict": count_dict,
            "Len Source Sents": len(parsed_source.sentences),
            "Headers": parsed_source.headers}, summaries


# call model and get count_dict and summary scores 
def generate_eval_summary_results(prompt, gold_summary, source_sents, source, retrieved_indices, vector_store, es, ps, debug=False, threshold = 0.25):
    count_dict = {}
    sum_results = []
    summaries = []
    for i in tqdm(range(es.num_calls), desc='Generating Summaries', total=es.num_calls):
        summary = query_ollama_once(prompt, ps.model, ps.max_tokens) if not debug else gold_summary
        summary_sents = nltk.sent_tokenize(summary)

        count_dict, attributions, unatributed_count = get_most_represented_source_sentences(summary_sents, source_sents, vector_store, count_dict, es, threshold)
        attributed_count = len(attributions) - unatributed_count
        retrieved_attributions = 0
        for src_idx, count in count_dict.items():
            if src_idx in retrieved_indices:
                retrieved_attributions += count

        sum_perc_attributed = attributed_count/len(attributions)
        ret_perc_attributed = retrieved_attributions/len(attributions)
        ret_attribution_share = retrieved_attributions/attributed_count if attributed_count != 0 else 0
        sum_results.append({
            "Rouge": es.scorer.score(gold_summary, summary),
            #"SummaC": model_conv.score([source], [summary]),
            "Summary Attribution Percentage": sum_perc_attributed,
            "Retrieved Sentence Attribution Percentage":ret_perc_attributed,
            "Retrieved Sentence Attribution Share": ret_attribution_share,
            "Len Summary Sents": len(attributions)
        })
        summaries.append(summary)

    return count_dict, sum_results, summaries


# Get count_dict for most represented source sentences, also reporting attribution tuples and number unattributed 
def get_most_represented_source_sentences(summary_sents, source_sents, vs, count_dict, es, threshold=0.5):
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