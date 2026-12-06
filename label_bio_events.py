import os
import json
import torch
import argparse
import pandas as pd
from transformers import AutoModelForTokenClassification, AutoTokenizer
from nltk.tokenize import TreebankWordTokenizer

from evaluate import parse_source

#REPO = "jorggg/bio"
#bio_pretrain_model_dir = "./final/seed42/best"
bio_pretrain_model_dir = "./bio_local"
bio_tokenizer = AutoTokenizer.from_pretrained(bio_pretrain_model_dir)
bio_model = AutoModelForTokenClassification.from_pretrained(bio_pretrain_model_dir).eval()
word_tok = TreebankWordTokenizer()

EVENTS_FILE_NAME = "bio_event_probs.json"


def get_bio_labels(bio_data_folder, source):
    bio_event_file = os.path.join(bio_data_folder, EVENTS_FILE_NAME)
    if os.path.exists(bio_event_file):
        return

    parsed_source = parse_source(source)
    bio_events = label_bio_events(parsed_source.sentences)
    with open(bio_event_file, "w") as file:
        json.dump(bio_events, file, indent=4)


# label bio events at the token level
# sent_id, word, word_id, char_start, char_end, prob, event bool
@torch.no_grad()
def label_bio_events(sentences, threshold=0.2, batch_size=32):
    items = [it for it in split_text(sentences) if it[1]]   # drop sentences with no words, but keep original ids
    events = []
    for b in range(0, len(items), batch_size):
        batch = items[b:b + batch_size]
        words = [item[1] for item in batch]
        enc = bio_tokenizer(words, is_split_into_words=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
        probs = bio_model(**enc).logits.softmax(-1)[..., 1]

        for i, (si, words, spans) in enumerate(batch):
            prev = None
            for t, w in enumerate(enc.word_ids(i)):
                if w is None or w == prev:
                    continue
                prev = w
                p = probs[i, t].item()
                events.append({"sent": si, "word": words[w], "word_id": w, "start": spans[w][0], "end": spans[w][1], "prob": p, "event": p > threshold})
    
    return events


# splits text into list of sentence indices, words, spans
def split_text(sentences):
    out = []
    for si, sent in enumerate(sentences):
        spans = list(word_tok.span_tokenize(sent))
        words = [sent[a:b] for a, b in spans]
        out.append((si, words, spans))
    return out


DATA_FILE = "bios_filtered.csv.gz"
PER_BIO_REPOS = "per_bio_repos"
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--n", type=int) # number of articles to look at
    group.add_argument("--bio", nargs='+', type=str) # specify a biography
    parser.add_argument("--data_folder", type=str, default='data')

    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.data_folder, DATA_FILE))
    if args.bio:
        rows = df[df["title"].isin(args.bio)]
    else:
        rows = df.sample(n=args.n, random_state=42) if args.n else df.sample(n=1, random_state=42)

    for i, row in rows.iterrows():
        title = row["title"].replace(" ","")
        source = row["full_text"]

        bio_data_folder = os.path.join(args.data_folder, PER_BIO_REPOS, title)
        os.makedirs(bio_data_folder, exist_ok=True)

        get_bio_labels(bio_data_folder, source)