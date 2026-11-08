import re
import csv
from datasets import load_dataset
from transformers import DistilBertTokenizer

THRESHOLD = 1000

# load wiki summary data data from huggingface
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