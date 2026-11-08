import argparse
import os
import nltk
import json
import pandas as pd
import numpy as np
import re

from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm
from dataclasses import dataclass
#from summac.model_summac import SummaCConv

from model import query_ollama_once
from vector import build_vectorstore
from evaluate import get_most_represented_source_sentences, plot_histogram, plot_sentence_representation

HUG_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

RETRIEVAL_QUERIES = {
    "General": "biography overview, major life events, accomplishments",
    "Career": "career, profession, occupation, work history, achievements, awards",
    "Personal": "personal life, family, marriage, relationships, upbringing",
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


DROP_SECTIONS = {"see also", "references", "external links", "further reading",
                 "notes", "footnotes", "bibliography", "sources", "citations"}
HEADER_LINE_RE = re.compile(r"^\s*(={2,})\s*([^=\n]+?)\s*\1\s*$") # group 1 is =+, group 2 is section header name

@dataclass
class ParsedSource:
    sentences: list   # content sentences only
    headers: dict     # {idx of first sentence after the header: title}, main (==) headers only
    blocks: list      # used for rendering, stores blanks, headers, and text differently


# get rid of bolded words, headers, see unwanted sections. A
# Also find eturn main headers with their corresponding sentence num
# split using nltk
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
            blocks.append(blocks.append(("blank", None)))
            continue

        sents = nltk.sent_tokenize(line)
        blocks.append(("text", list(range(len(sentences), len(sentences) + len(sents)))))
        sentences.extend(sents)
    
    return ParsedSource(sentences, headers, blocks)
                
    
# get the source to give to the prompt, bolding any retrieved elements
def render_source(parsed, retrieved_sentences=[], mask_headers=False):
    retrieved_indices = [r.metadata["idx"] for r in retrieved_sentences]
    lines = []
    for kind, block in parsed.blocks:
        if kind == "header":
            if not mask_headers:
                lines.append(block)
        elif kind == "blank":
            lines.append("")
        else: #bold retrieved
            lines.append(" ".join(f"**{parsed.sentences[i]}**" if i in retrieved_indices else parsed.sentences[i]for i in block))
    return "\n".join(lines).strip()
            

def generate_prompts(source, vector_store, k, summary_modes, retrieval_modes, retrieval_display_modes, mask_headers):
    parsed_source = parse_source(source)
    prompts = {}
    all_retrieved_sentences = []
    for summary_mode in summary_modes:
        query = RETRIEVAL_QUERIES[summary_mode]

        for retrieval_mode in retrieval_modes:
            retrieved_sentences = []
            mask_tag = ""
            disp_tag = ""
            prompt = GENERATION_PROMPTS[summary_mode]
            if retrieval_mode == "No_RAG":
                source = render_source(parsed_source, retrieved_sentences, mask_headers)
                prompt += f"\n\n {source}"
                prompt_name = f"{summary_mode}-{retrieval_mode_name}{disp_tag}{mask_tag}"
                prompts[prompt_name] = prompt
                all_retrieved_sentences.append(retrieved_sentences)

            else:
                retrieval_mode_name = "std" if retrieval_mode == "Std_RAG" else "evnt"
                retrieved_sentences = retrieve_examples(vector_store, k, query, retrieval_mode_name)
                
                for retrieval_display_mode in retrieval_display_modes:
                    if retrieval_display_mode == "Soft":
                        prompt += "Potentially relevant sentences are bolded. "
                        source = render_source(parsed_source, retrieved_sentences, mask_headers)
                        prompt += f"\n\n {source}"
                        mask_tag = "-M" if mask_headers else ""
                        disp_tag = "-S"
                    else:
                        prompt = HARD_GENERATION_PROMPTS[summary_mode]
                        prompt += "\n".join([r.pag_content for r in retrieved_sentences])
                        disp_tag = "-H"

                    prompt_name = f"{summary_mode}-{retrieval_mode_name}{disp_tag}{mask_tag}"
                    prompts[prompt_name] = prompt
                    all_retrieved_sentences.append(retrieved_sentences)

    return prompts, all_retrieved_sentences


# TO DO implement evnt retrieval
def retrieve_examples(vector_store, k, query, mode="std"):
    retriever = vector_store.as_retriever(search_kwargs={"k": k}) # number of documents to look up
    return retriever.invoke(query)


def generate_eval_summary_results(prompt, eval_k, gold_summary, source_sents, source, model_conv, vector_store, nli_model, embeddings, scorer, num_calls, model, max_tokens, debug=False, threshold = 0.25):
    count_dict = {}
    sum_results = []
    for i in tqdm(range(num_calls), desc='Generating Summaries', total=num_calls):
        summary = query_ollama_once(prompt, model, max_tokens) if not debug else gold_summary
        summary_sents = nltk.sent_tokenize(summary)

        count_dict, attributions, unatributed_count = get_most_represented_source_sentences(summary_sents, source_sents, vector_store, count_dict, nli_model, embeddings, eval_k, threshold)
        perc_unattributed = unatributed_count/len(attributions)
        sum_results.append({
            "Rouge": scorer.score(gold_summary, summary),
            #"SummaC": model_conv.score([source], [summary]),
            "Percentage Unattributed": perc_unattributed
        })

    return count_dict, sum_results


# RUNTIME args.n * len(args.prompting_mode) * len(args.summary_mode) * args.num_calls
def main(args):
    df = pd.read_csv('bios_filtered.csv.gz')
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2'])
    nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-base')
    embeddings = HuggingFaceEmbeddings(model_name = HUG_EMBEDDING_MODEL)
    #model_conv = SummaCConv(models=["vitc"], bins='percentile', granularity="sentence", nli_labels="e", device="cpu", start_file="default", agg="mean")
    model_conv = None
    if args.bio:
        rows = df[df["title"].isin(args.bio)]
    else:
        rows = df.sample(n=args.n, random_state=42) if args.n else df.sample(n=1, random_state=42)
    
    all_results = {}
    for i, row in rows.iterrows():
        title = row["title"].replace(" ","")
        source = row["full_text"]

        out_folder = os.path.join(args.out_folder, title)

        parsed_source = parse_source(source)
        source_sents = parsed_source.sentences
        vector_store = build_vectorstore(source_sents, out_folder, embeddings)

        prompts, retrieved_sentences = generate_prompts(source, vector_store, args.prompt_k, args.summary_mode, args.prompting_mode, args.retrieval_mode, args.mask_headers)
        gold_summary = row["summary"]

        results = []
        for prompt_name, prompt in prompts.items(): #prompting_mode by summary_mode prompts
            count_dict, sum_results = generate_eval_summary_results(prompt, args.eval_k, gold_summary, source_sents, source, model_conv, vector_store, nli_model, embeddings, scorer, args.num_calls, args.model, args.max_tokens, debug=args.debug)
            rouge1_f1 = np.array([d["Rouge"]["rouge1"].fmeasure for d in sum_results])
            rouge2_f1 = np.array([d["Rouge"]["rouge2"].fmeasure for d in sum_results])
            perc_unat = np.array([d["Percentage Unattributed"] for d in sum_results])
            #summac = np.array([d["SummaC"] for d in sum_results])
            results.append({"Prompt": prompt_name,
                        "Avg Rouge 1 F1": np.mean(rouge1_f1),
                        "Rouge 1 F1 Std": np.std(rouge1_f1),
                        "Avg Rouge 2 F1": np.mean(rouge2_f1),
                        "Rouge 2 F1 Std": np.std(rouge2_f1),
                        #"Avg SummaC Conv": np.mean(summac),
                        #"SummaC Std": np.std(summac),
                        "Percentage Unattributed": np.mean(perc_unat),
                        "Count Dict": count_dict})

            #plot_histogram(count_dict, f"{title}-{prompt_name}", out_folder)
        plot_sentence_representation(results, parsed_source.headers, f"{title}", len(source_sents), out_folder, retrieved_sentences, ncols = len(args.prompting_mode))
        all_results[title] = results

        if args.out_folder:
            with open(os.path.join(args.out_folder,f"output.json"), "w") as f:
               json.dump(all_results, f, indent=4)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--retrieval_mode", nargs='+', required=True, choices=["No_RAG", "Std_RAG", "Evnt_RAG"]) 
    parser.add_argument("--summary_mode", nargs='+', required=True, choices=["General", "Career", "Personal"])
    parser.add_argument("--retrieval_display_mode", nargs='+', required=True, choices=["Hard", "Soft"])

    parser.add_argument("--model", type=str, default="tinyllama:latest")

    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--out_folder", type=str, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mask_headers", action="store_true") # mask section headers
    parser.add_argument("--num_calls", type=int, default=1) # number of calls per source
    parser.add_argument("--eval_k", type=int, default=10) # number of retrieved elements to speed up evaluation
    parser.add_argument("--prompt_k", type=int, default=10) # number of retrieved elements for standard rag mode

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--n", type=int) # number of articles to look at
    group.add_argument("--bio", nargs='+', type=str) # specify a biography
    
    args = parser.parse_args()

    main(args)

