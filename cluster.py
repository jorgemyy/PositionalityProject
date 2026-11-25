import torch
import nltk
import json
import os
import csv
import argparse
import pandas as pd
import numpy as np
from itertools import combinations
from nltk.tokenize import TreebankWordTokenizer
from transformers.tokenization_roberta import RobertaTokenizer
from scipy.special import softmax

from PairedRL.train_event_coref import convert_examples_to_features, feature2vector, RteProcessor, RobertaForSequenceClassification
from transformers import AutoModelForTokenClassification, AutoTokenizer


#REPO = "jorggg/bio"
device_str = "cuda" if torch.cuda.is_available() else "cpu"
coref_pretrain_model_dir = "./roberta-large" #"/Users/jorgemy/models/roberta-large"
bio_pretrain_model_dir = "./final/seed42/best" #"./bio_local"
word_tok = TreebankWordTokenizer()

EVENTS_FILE_NAME = "bio_event_probs.json"
COREF_FILE_NAME = "coref.test"
COREF_SCORED_FILE_NAME = "coref_scored.csv"
# produce csv with columns:
# event1-ID, event2-ID, event1-sent, event1-evnt-start, event1-evnt-end, event2-sent, event2-evnt-start, event2-evnt-end, coref score
def score_coref_events(bio_data_folder, source):
    bio_event_file = os.path.join(bio_data_folder, EVENTS_FILE_NAME)
    if os.path.exists(bio_event_file):
        with open(bio_event_file, "r") as file:
            bio_events = json.load(file)
    else:
        bio_events = label_bio_events(source)
        with open(bio_event_file, "w") as file:
            json.dump(bio_events, file, indent=4)

    coref_file = os.path.join(bio_data_folder, COREF_FILE_NAME)
    if os.path.exists(coref_file):
        with open(coref_file, mode="r") as file:
            coref_array = list(csv.reader(file, delimiter="\t"))
    else:
        coref_array = get_coref_array(bio_events)
        with open(coref_file, "w") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerows(coref_array)

    scores = score_coref(coref_file)
    scored_coref_array = [a[:5] + a[13:16] + [scores[i]] for i, a in enumerate(coref_array)]

    coref_scored_file = os.path.join(bio_data_folder, COREF_SCORED_FILE_NAME)
    with open(coref_scored_file, "w") as file:
        writer = csv.writer(file)
        writer.writerows(scored_coref_array)

    return scores


# label bio events at the token level, creating a json with a list of dicts with keys:
# sent_id, word, word_id, char_start, char_end, prob, event bool
@torch.no_grad()
def label_bio_events(text, threshold=0.5, batch_size=32):
    bio_tokenizer = AutoTokenizer.from_pretrained(bio_pretrain_model_dir)
    bio_model = AutoModelForTokenClassification.from_pretrained(bio_pretrain_model_dir).eval()

    items = split_text(text)
    events = []

    for b in range(0, len(items), batch_size):
        batch = items[b:b+batch_size]
        words = [item[1] for item in batch]
        enc = bio_tokenizer(words, is_split_into_words=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
        probs = bio_model(**enc).logits.softmax(-1)[..., 1]

        for i, (si, words, spans) in enumerate(batch): # only predict first subword 
            prev = None
            for t, w in enumerate(enc.word_ids(i)):
                if w is None or w == prev:
                    continue
                p = probs[i, t].item()
                events.append({"sent": si, "word": words[w], "word_id": w, "start": spans[w][0], "end": spans[w][1], "prob": p, "event": p>threshold})
                prev = w

    return events


# splits text into list of sentence indices, words, spans
def split_text(text):
    out, cursor = [], 0
    for si, sent in enumerate(nltk.sent_tokenize(text)):
        sent_idx = text.find(sent, cursor) 
        if sent_idx == -1:
            raise ValueError(f"Could not locate sentence: {sent}")
        cursor = sent_idx + len(sent)

        spans = [(sent_idx + a, sent_idx + b) for a, b in word_tok.span_tokenize(sent)]
        words = [text[a:b] for a, b in spans]
        out.append((si, words[0:len(words)], spans[0:len(spans)]))
    
    return out


# reformat bio_events into coreferent event tsv for the pairedrl model
def get_coref_array(bio_events):
    reformated = reformat_df(pd.DataFrame(bio_events))
    all_pairs = list(combinations(reformated, 2)) # get all airwise combinations
    # pairedrl format: 
    # event1-id, event2-id, 
    # event1-sent, event1-trigger-start-word, event1-trigger-end-word, 8 labels for arguments (-1 if not existant), 
    # event2-sent, event2-trigger-start-word, event2-trigger-end-word, 8 labels for arguments
    # gold label (0 if not existant)
    return [[s1[0], s2[0]] + s1[1:] + ([-1]*8) + s2[1:] + ([-1]*8) + [0] for s1, s2 in all_pairs]
    

def reformat_df(bio_df):
    grouped = bio_df.groupby('sent', as_index=False).agg(list)
    sent_id_feats = []
    for _, row in grouped.iterrows():
        sent_words = []
        last_word_id = -1
        event_ids = []
        for i, word in enumerate(row["word"]):
            # do not double add subwords
            word_id = row["word_id"][i]
            if word_id != last_word_id:
                sent_words.append(word)

            if row["event"][i] and word_id not in event_ids:
                event_ids.append(word_id)
            
            last_word_id = word_id

        event_start_end = []
        i = 0
        # get trigger start word and end word (ie. if there are consecutive triggers)
        while i < len(event_ids):
            id = event_ids[i]
            for j in range(i+1, len(event_ids)):
                if event_ids[j] - event_ids[i] != 1:
                    break
                i += 1
            event_start_end.append((id, event_ids[i]))
            i += 1

        # one row for each event trigger
        for (e_start, e_end) in event_start_end:
            sent_id_feats.append([f"{row['sent']}-{e_start}-{e_end}", " ".join(sent_words), e_start, e_end])

    return sent_id_feats


# code adapted from PairedRL.train_event_coref.py
def score_coref(coref_file):
    processor = RteProcessor()
    test_examples = processor.get_ECB_plus_NLI_unlabeled_test(coref_file)
    print("Retrieved Examples")

    label_list = [0, 1]
    num_labels = len(label_list)
    device = torch.device(device_str)

    model = RobertaForSequenceClassification(num_labels)
    tokenizer = RobertaTokenizer.from_pretrained(coref_pretrain_model_dir, do_lower_case=True)

    state_dict = model.load_state_dict(torch.load('PairedRL/model/f1_0.8034644021568709.pt', map_location=device))
    model.to(device)
    model.eval()

    print("Model loaded")

    max_seq_length = 128
    output_mode = "classification"
    test_features = convert_examples_to_features(
        test_examples, label_list, max_seq_length, tokenizer, output_mode,
        cls_token_at_end=False,  # bool(args.model_type in ['xlnet']),            # xlnet has a cls token at the end
        cls_token=tokenizer.cls_token,
        cls_token_segment_id=0,  # 2 if args.model_type in ['xlnet'] else 0,
        sep_token=tokenizer.sep_token,
        sep_token_extra=True,
        # bool(args.model_type in ['roberta']),           # roberta uses an extra separator b/w pairs of sentences, cf. github.com/pytorch/fairseq/commit/1684e166e3da03f5b600dbb7855cb98ddfcd0805
        pad_on_left=False,  # bool(args.model_type in ['xlnet']),                 # pad on the left for xlnet
        pad_token=tokenizer.convert_tokens_to_ids([tokenizer.pad_token])[0],
        pad_token_segment_id=0)  # 4 if args.model_type in ['xlnet'] else 0,)

    print("Feats loaded")

    eval_all_pair_ids = [f.pair_id for f in test_features]

    eval_batch_size=64
    eval_data, eval_sampler, test_dataloader = feature2vector(test_features, eval_batch_size)

    print("***** Running test *****")
    print("  Num examples = %d", len(test_features))

    preds = []
    gold_label_ids = []
    print('Evaluating...')
    i = 0
    for input_ids, input_mask, segment_ids, span_a_mask, a_arg0_mask, a_arg1_mask, a_loc_mask, a_time_mask, span_b_mask, b_arg0_mask, b_arg1_mask, b_loc_mask, b_time_mask, cls_mask, label_ids in test_dataloader:

        input_ids = input_ids.to(device)
        input_mask = input_mask.to(device)
        segment_ids = segment_ids.to(device)
        span_a_mask = span_a_mask.to(device)
        a_arg0_mask = a_arg0_mask.to(device)
        a_arg1_mask = a_arg1_mask.to(device)
        a_loc_mask = a_loc_mask.to(device)
        a_time_mask = a_time_mask.to(device)

        span_b_mask = span_b_mask.to(device)
        b_arg0_mask = b_arg0_mask.to(device)
        b_arg1_mask = b_arg1_mask.to(device)
        b_loc_mask = b_loc_mask.to(device)
        b_time_mask = b_time_mask.to(device)

        cls_mask = cls_mask.to(device)

        label_ids = label_ids.to(device)
        gold_label_ids += list(label_ids.detach().cpu().numpy())

        with torch.no_grad():
            logits = model(input_ids, input_mask, span_a_mask, a_arg0_mask, a_arg1_mask, a_loc_mask, a_time_mask,
                            span_b_mask, b_arg0_mask, b_arg1_mask, b_loc_mask, b_time_mask, cls_mask)

        if len(preds) == 0:
            preds.append(logits.detach().cpu().numpy())
        else:
            preds[0] = np.append(preds[0], logits.detach().cpu().numpy(), axis=0)

        if i % 100 == 0:
            print(i)
        
        i += 1

    preds = preds[0]

    pred_probs = softmax(preds, axis=1)
    score_for_print = list(pred_probs[:, 1])

    return score_for_print


PER_BIO_REPOS = "per_bio_repos"
DATA_FILE = "bios_filtered.csv.gz"
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=1) # number of articles to look at
    parser.add_argument("--data_folder", type=str, default='data')

    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.data_folder, DATA_FILE))
    rows = df.sample(n=args.n, random_state=42)

    for i, row in rows.iterrows():
        title = row["title"].replace(" ","")
        source = row["full_text"]

        bio_data_folder = os.path.join(args.data_folder, PER_BIO_REPOS, title)
        os.makedirs(bio_data_folder, exist_ok=True)

        score_coref_events(bio_data_folder, source)
