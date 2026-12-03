import argparse
import os
import json
import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
#from summac.model_summac import SummaCConv

from evaluate import get_results
from cluster import cluster

HUG_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
DATA_FILE = "bios_filtered.csv.gz"
PER_BIO_REPOS = "per_bio_repos"
COREF_SCORED_CSV = "coref_scored.csv"

@dataclass
class PromptSettings:
    prompt_k: int
    summary_modes: list # General, Career, Personal Life
    retrieval_modes: list # Standard, Event
    retrieval_display_modes: list # Hard, Soft
    mask_headers: list # True, False
    model: str
    max_tokens: int

@dataclass
class EvalSettings:
    eval_k: int
    model_conv: None #SummaCConv -> for summaC
    nli_model: CrossEncoder # for entailments
    scorer:  rouge_scorer.RougeScorer # for rouge
    num_calls: int 

def save_clusters(cluster_dicts, path):
    cluster_to_sent, sent_to_cluster, sent_id_to_sent = cluster_dicts

    data = {
        "cluster_to_sent": cluster_to_sent,
        "sent_to_cluster": sent_to_cluster,
        "sent_id_to_sent": sent_id_to_sent
    }

    with open(path, "w") as f:
        json.dump(data, f)


def load_clusters(path):
    with open(path, "r") as f:
        data = json.load(f)

    return (
        {int(k): v for k, v in data["cluster_to_sent"].items()},
        {int(k): v for k, v in data["sent_to_cluster"].items()},
        {int(k): v for k, v in data["sent_id_to_sent"].items()}
    )


# NUM_PROMPTS = args.n * num_calls * len(mask_headers) * len(args.summary_mode) * (1 + len(args.retrieval_mode) * len(args.retrieval_display_mode))
# -> added fact that mask_headers only runs max once for hard retrieval because it is effectively no different than unmask headers
# Full experiment = N * C * (3 * (1 + 2 * 2) + 3 * (1 + 2 * 1)) = 24NC
def main(args):
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2'])
    nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-base')
    #model_conv = SummaCConv(models=["vitc"], bins='percentile', granularity="sentence", nli_labels="e", device="cpu", start_file="default", agg="mean")
    model_conv = None
    embeddings = HuggingFaceEmbeddings(model_name = HUG_EMBEDDING_MODEL)

    to_bool = {"True": True, "False": False}
    mask_headers = [to_bool[m] for m in args.mask_headers]

    ps = PromptSettings(args.prompt_k, 
                        args.summary_mode, 
                        args.retrieval_mode, 
                        args.retrieval_display_mode, 
                        mask_headers, 
                        args.model, 
                        args.max_tokens)
    
    es = EvalSettings(args.eval_k, 
                      model_conv, 
                      nli_model, 
                      scorer,
                      args.num_calls)

    df = pd.read_csv(os.path.join(args.data_folder, DATA_FILE))
    if args.bio:
        rows = df[df["title"].isin(args.bio)]
    else:
        rows = df.sample(n=args.n, random_state=42) if args.n else df.sample(n=1, random_state=42)
    
    all_results = {}
    summary_rows = []
    for i, row in rows.iterrows():
        title = row["title"].replace(" ","")
        source = row["full_text"]
        gold_summary = row["summary"]

        bio_data_folder = os.path.join(args.data_folder, PER_BIO_REPOS, title)
        os.makedirs(bio_data_folder, exist_ok=True)

        coref_scored_csv = os.path.join(bio_data_folder, COREF_SCORED_CSV)
        cluster_dicts = None
        if not os.path.exists(coref_scored_csv):
            if "Evnt RAG" in args.retrieval_mode:
                print(f"Must create coreference scores for {title} with scripts/get_coref_scores.sh before doing event rag")
                return
        else:
            cluster_path = os.path.join(bio_data_folder,"clusters.json")
            if not os.path.exists(cluster_path):
                cluster_dicts = cluster(coref_scored_csv, args.coref_threshold, args.cluster_method)
                save_clusters(cluster_dicts, cluster_path)
            else:
                cluster_dicts = load_clusters(cluster_path)

        all_results[title], sum_rows = get_results(source, gold_summary, bio_data_folder, embeddings, title, ps, es, cluster_dicts, args.debug)
        summary_rows.extend(sum_rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    mod = "" if args.model == "tinyllama:latest" else f"-{args.model}"
    file_name = f"out{mod}-{args.num_calls}-{timestamp}.json" 
    rows_file_name = f"summaries-{args.num_calls}-{timestamp}.json"
    with open(os.path.join(args.results_folder,file_name), "w") as f:
        json.dump(all_results, f, indent=4)

    with open(os.path.join(args.results_folder,rows_file_name), "w") as f:
        json.dump(summary_rows, f, indent=4)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--retrieval_mode", nargs='+', required=True, choices=["Std RAG", "Evnt RAG"]) 
    parser.add_argument("--summary_mode", nargs='+', required=True, choices=["General", "Career", "Personal"])
    parser.add_argument("--retrieval_display_mode", nargs='+', required=True, choices=["Hard", "Soft"])
    parser.add_argument("--mask_headers", nargs="+", required=True, choices=['True', 'False'])

    parser.add_argument("--model", type=str, default="tinyllama:latest")

    parser.add_argument("--max_tokens", type=int, default=250)
    parser.add_argument("--results_folder", type=str, default='results')
    parser.add_argument("--data_folder", type=str, default='data')

    parser.add_argument("--num_calls", type=int, default=1) # number of calls per source
    parser.add_argument("--eval_k", type=int, default=10) # number of retrieved elements to speed up evaluation
    parser.add_argument("--prompt_k", type=int, default=10) # number of retrieved elements for standard rag mode

    parser.add_argument("--coref_threshold", type=float, default=0.3)
    parser.add_argument("--cluster_method", type=str, default="average")

    parser.add_argument("--debug", action="store_true")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--n", type=int) # number of articles to look at
    group.add_argument("--bio", nargs='+', type=str) # specify a biography
    
    args = parser.parse_args()

    main(args)

