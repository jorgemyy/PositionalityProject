from pathlib import Path
import pandas as pd
import argparse
from datasets import load_dataset
import re, csv
import pyarrow.parquet as pq
import pyarrow.dataset as ds_arrow
import pyarrow.compute as pc
import huggingface_hub, csv

from model import query_ollama_once

DATA_DIR = Path("data")
THRESHOLD = 1000
DATA_PATH = "/Users/jorgemy/.cache/huggingface/hub/datasets--jordiclive--wikipedia-summary-dataset/snapshots/5f9e666e90d0ddfd6413089f074019da08cdad52/df_withDescription.parquet"

def read_data(data_dir):
    list_of_dfs = []
    texts = []
    spec_char_right = ",.?!)';:"
    spec_char_left = "("
    spec_char_bin = "'’"
    for file in data_dir.rglob("*.csv"):
        if file.is_file():
            df = pd.read_csv(file)
            list_of_dfs.append(df)
            tokens = []
            text = ""
            for i, token in enumerate(list(df["token"])):
                if token in spec_char_right or i == 0 or tokens[i-1] in spec_char_left or (tokens[i-1] in spec_char_bin):
                    text += token
                else:
                    text += " " + token

                tokens.append(token)
            texts.append(text)

    return list_of_dfs, texts


def filter_data_from_wiki_data(threshold, start=0):
    bio_pattern = re.compile(r"[0-9]{3,4}\s*[-]\s*[0-9]{3,4}|\bborn\s+[0-9]{3,4}")
    career_pattern = r"=\s*Career\s*="
    pl_pattern = r"=\s*Personal Life\s*="

    ds = load_dataset("jordiclive/wikipedia-summary-dataset", split="train", streaming=True)
    ds = ds.skip(start)   # fast-forward past already-processed rows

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

            if added == threshold:
                break

            desc = row.get("description") or ""
            full_text = row.get("full_text") or ""

            if re.search(bio_pattern, desc) and re.search(career_pattern, full_text) and re.search(pl_pattern, full_text):
                writer.writerow([row.get("title", ""), desc, row.get("summary", ""), row.get("full_text", "")])
                added += 1

            if true_index % 100 == 0:
                print(f"{true_index} scanned, {added} kept")

    next_start = last_index + 1
    print(f"stopped at row {last_index}, kept {added}. Resume with start={next_start}")
    return next_start


def main(args):
    filter_data_from_wiki_data(2000)

    #dfs, texts = read_data(DATA_DIR)
    responses = {}
    #for text in texts[:1]:
    #    prompt = f"Summarize this document: \n{text}"
    #    responses[text] = query_ollama_once(prompt, args.model, args.max_tokens)
    
    #print(responses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="tinyllama:latest")
    parser.add_argument("--max_tokens", type=int, default=None)
    
    args = parser.parse_args()

    main(args)

