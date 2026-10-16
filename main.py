from pathlib import Path
import pandas as pd
import argparse
import re, csv
import nltk
from datasets import load_dataset
from rouge_score import rouge_scorer
from sentence_transformers import CrossEncoder
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import query_ollama_once

DATA_DIR = Path("data")
THRESHOLD = 1000
DATA_PATH = "/Users/jorgemy/.cache/huggingface/hub/datasets--jordiclive--wikipedia-summary-dataset/snapshots/5f9e666e90d0ddfd6413089f074019da08cdad52/df_withDescription.parquet"


def filter_data_from_wiki_data(threshold, start=0):
    bio_pattern = re.compile(r"[0-9]{3,4}\s*[--]\s*[0-9]{3,4}|\bborn\s+[0-9]{3,4}")

    ds = load_dataset("jordiclive/wikipedia-summary-dataset", split="train", streaming=True)
    print("Dataset loaded")

    mode = "w" if start == 0 else "a"
    write_header = start == 0

    added = 0
    last_index = start - 1   # tracks true position in the full dataset

    with open("bios_filtered.csv", mode, newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["title", "description", "summary", "full_text"])

        for i, row in enumerate(ds):
            true_index = start + i
            last_index = true_index

            if added > threshold:
                break

            desc = row.get("description") or ""

            if re.search(bio_pattern, desc):
                writer.writerow([row.get("title", ""), desc, row.get("summary", ""), row.get("full_text", "")])
                added += 1

            if true_index % 100 == 0:
                print(f"{true_index} scanned, {added} kept")

    next_start = last_index + 1
    print(f"stopped at row {last_index}, kept {added}. Resume with start={next_start}")
    return next_start


def split_sentences(text):
    return nltk.sent_tokenize(text)


def get_most_represented_source_sentences(summary, source, count_dict, nli_model, threshold=0.5, source_sents = None):
    if not source_sents:
        source_sents = split_sentences(source)
    
    summary_sents = split_sentences(summary)

    pairs = [
        (src, summ)
        for summ in summary_sents
        for src in source_sents
    ]
    raw_scores = nli_model.predict(pairs)
    entailment_scores = raw_scores[:, 1]
    
    attributions = []
    unattributed_count = 0
    n_src = len(source_sents)

    for i, summ in enumerate(summary_sents):
        row = entailment_scores[i * n_src : (i + 1) * n_src]
        best_idx = int(row.argmax())
        best_score = float(row[best_idx])

        if best_score >= threshold:
            count_dict[best_idx] = count_dict.get(best_idx, 0) + 1
            attributions.append((summ, best_idx, best_score))
        else:
            unattributed_count += 1
            attributions.append((summ, None, best_score))

    return count_dict, attributions, unattributed_count


def plot_histogram(count_dict, title, out_file):
    plt.bar(count_dict.keys(), count_dict.values(), color='skyblue', edgecolor='black', alpha=0.7)

    plt.title(f"Heat map for {title}")
    plt.xlabel('Source Sentences')
    plt.ylabel('Frequency (Count)')

    if not out_file:
        plt.show()
    else:
        plt.savefig(f"{out_file}.png")


def print_stats(all_results):
    for results in all_results:
        print("Title: " + results[0]["Title"][:-1])
        print("Average Rouge 1 F1: " + str(sum(d["Rouge"]["rouge1"].fmeasure for d in results) / len(results)))
        print("Average Rouge 2 F1: " + str(sum(d["Rouge"]["rouge2"].fmeasure for d in results) / len(results)))
        print("Percentage Unattributed: " + str(sum(d["Percentage Unattributed"] for d in results) / len(results)))
        print("\n\n")

def main(args):
    df = pd.read_csv('bios_filtered.csv.gz')
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2'])
    nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-base')

    rows = df.sample(n=1, random_state=42)
    
    all_results = []
    for i, row in rows.iterrows():
        results = []
        title = row["title"]
        source = row["full_text"]

        prompt = f"Summarize this document: \n{source}"
        
        gold_summary = row["summary"]

        source_sents = split_sentences(source)
        count_dict = {}
        for i in tqdm(range(args.num_calls), desc='Generating Summaries', total=args.num_calls):
            summary = query_ollama_once(prompt, args.model, args.max_tokens)

            count_dict, attributions, unnatributed_count = get_most_represented_source_sentences(summary, source, count_dict, nli_model, threshold=0.25, source_sents=source_sents)
            perc_unattributed = unnatributed_count/len(attributions)
            results.append({
                "Title": f"{title} {i+1}",
                "Rouge": scorer.score(gold_summary, summary),
                "Percentage Unattributed": perc_unattributed
            })

        all_results.append(results)
        plot_histogram(count_dict, title, args.out_file)
    
    print_stats(all_results)
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="tinyllama:latest")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--num_calls", type=int, default=1)
    parser.add_argument("--out_file", type=str, default=None)
    
    args = parser.parse_args()

    main(args)

