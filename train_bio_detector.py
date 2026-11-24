import optuna
import wandb
import gc
import torch
import argparse
import nltk 
import os
import xml.etree.ElementTree as ET
import numpy as np
from nltk.tokenize import TreebankWordTokenizer
from datetime import datetime
from sklearn.metrics import precision_recall_fscore_support, f1_score
from transformers import DataCollatorForTokenClassification, AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments, set_seed
from datasets import load_dataset, DatasetDict, Dataset, concatenate_datasets, load_from_disk

MODEL = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
collator = DataCollatorForTokenClassification(tokenizer)
tb_tok = TreebankWordTokenizer()
wandb.login()

# Load wikibio sentences into the format {tokens: [], labels: []}
def wikibio_sentences(positive=("EVENT",)):
    df = load_dataset("marco-stranisci/wikibio", split="train").to_pandas()
    df = df[df["token"].notna() & (df["token"].str.strip() != "")] #filter dataset just in case
    df["is_event"] = df["label"].isin(positive).astype(int)
    df["doc"] = (df["sentence"].diff() < 0).cumsum()
    return Dataset.from_list([
        {"tokens": g["token"].tolist(), "labels": g["is_event"].tolist()}
        for _, g in df.groupby(["doc", "sentence"], sort=False)
    ])


# Load timebank sentences into the format {tokens: [], labels: []}
def timebank_sentences(path):
    datasets = []
    for root, dirs, files in os.walk(path): # walk through each tml doc and concatenate them
        for filename in files:
            datasets.append(timebank_sentences_from_doc(os.path.join(root, filename)))
    return concatenate_datasets(datasets)


# for a given tml doc, get the format {tokens: [], labels: []}
def timebank_sentences_from_doc(path):
    root = ET.parse(path).getroot()
    text, spans = flatten(root)
    if spans:
        cut = text.rfind("\n", 0, spans[0][0]) + 1   # start of the line with the first event (ignoring metadata at the top)
        text = text[cut:]
        spans = [(s - cut, e - cut) for s, e in spans]
    return label_sentences(text, spans)


# break down text into spans of each event
def flatten(text_el):
    parts, spans, pos = [], [], 0
    def walk(el):
        nonlocal pos
        if el.text:
            parts.append(el.text)
            pos += len(el.text)
        for child in el:
            start = pos
            walk(child)
            if child.tag == "EVENT":
                spans.append((start, pos))
            if child.tail: #continue with tail
                parts.append(child.tail)
                pos += len(child.tail)
    walk(text_el)
    return "".join(parts), spans


# label sentences into {tokens: [], labels: []} based on text and spans marking events
def label_sentences(text, spans):
    out, cursor = [], 0
    for sent in nltk.sent_tokenize(text):
        sent_idx = text.find(sent, cursor) #start from cursor
        if sent_idx == -1:
            raise ValueError(f"Could not locate sentence: {sent}")
        cursor = sent_idx + len(sent)
        tokens, labels = [], []
        for span_start, span_end in tb_tok.span_tokenize(sent):
            span_start_shifted, span_end_shifted = sent_idx + span_start, sent_idx + span_end
            tokens.append(sent[span_start:span_end])
            labels.append(int(any(span_start_shifted < e and span_end_shifted > s for s, e in spans)))
        if tokens: 
            out.append({"tokens": tokens, "labels": labels})
    return Dataset.from_list(out)


# load encoded tokens from disk
def load_splits(enc_path):
    return load_from_disk(enc_path)


# build and save encoded data from timebank and wikibio data
def build_splits(tb_path, enc_path, seed=42):
    wikibio_ds = wikibio_sentences()
    timebank_ds = timebank_sentences(tb_path)

    wiki_train_test = wikibio_ds.train_test_split(test_size=2/3, seed=seed)
    wiki_test_dev = wiki_train_test["test"].train_test_split(test_size=0.5, seed=seed)
    tb_train_eval = timebank_ds.train_test_split(test_size=0.1, seed=seed)
    train = concatenate_datasets([tb_train_eval["train"], wiki_train_test["train"]]).shuffle(seed=seed)
    ds_splits = DatasetDict({
        "train": train,
        "test": wiki_test_dev["train"],
        "dev": wiki_test_dev["test"],
        "tb_eval": tb_train_eval["test"] #used to monitor model's performance on only tb data
    })

    def encode(batch):
        enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=128)
        all_labels = []
        for i, word_labels in enumerate(batch["labels"]):
            prev, out = None, []
            for w in enc.word_ids(i):
                out.append(-100 if (w is None or w == prev) else word_labels[w]) #only label first subword, will mask out -100 labels
                prev = w
            all_labels.append(out)
        enc["labels"] = all_labels
        return enc

    enc = ds_splits.map(encode, batched=True, remove_columns=ds_splits["train"].column_names)
    enc.save_to_disk(f"{enc_path}")
    return enc


# custom compute metrics for training
def compute_metrics(p):                                
    logits, labels = p
    preds = logits.argmax(-1)
    mask = labels != -100
    y, yhat = labels[mask], preds[mask]
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", pos_label=1)
    return {"precision": pr, "recall": rc, "f1": f1, "macro_f1": f1_score(y, yhat, average="macro")}


# factories for training

def new_model():
    return AutoModelForTokenClassification.from_pretrained(MODEL, num_labels=2)

def make_args(out_dir, lr, bs, seed, run_name, epochs=5):
    return TrainingArguments(
        output_dir=out_dir, eval_strategy="epoch", save_strategy="epoch",
        learning_rate=lr, per_device_train_batch_size=bs,
        per_device_eval_batch_size=64, num_train_epochs=epochs,
        weight_decay=0.01, logging_steps=10, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="wikibio_f1",
        greater_is_better=True, report_to="wandb", run_name=run_name, seed=seed)

def make_trainer(enc, args):
    set_seed(args.seed)
    return Trainer(model=new_model(), args=args, train_dataset=enc["train"],
                   eval_dataset={"wikibio": enc["dev"], "timebank": enc["tb_eval"]}, data_collator=collator,
                   processing_class=tokenizer,
                   compute_metrics=compute_metrics)

# use trials to find the best hyperparameters
def make_objective(enc, epochs, timestamp):
    def objective(trial):
        lr = trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True)
        bs = trial.suggest_categorical("batch_size", [8, 16, 32])
        args = make_args(f"./results/{timestamp}/trials/trial_{trial.number}", lr, bs, 42, f"trial-{trial.number}", epochs)
        trainer = make_trainer(enc, args)
        trainer.train()
        f1 = trainer.evaluate()["eval_wikibio_f1"]
        wandb.finish()
        del trainer; gc.collect(); torch.cuda.empty_cache()
        return f1
    return objective


# build or load encoding, create a study, optimize parameters and return the study
def inspect_hyper_params(args, timestamp):
    if os.path.exists(args.enc_split_path):
        enc = load_splits(args.enc_split_path)
    else:
        enc = build_splits(args.tb_data_path, args.enc_split_path, args.seed)
    study = optuna.create_study(direction="maximize")
    study.optimize(make_objective(enc, args.epochs, timestamp), n_trials=args.n_trials)
    print(study.best_params, study.best_value)
    print(study.trials_dataframe())
    return study, enc


# train and evaluate model
def final_run(seed, params, enc, timestamp, epochs=5):
    args = make_args(f"./results/{timestamp}/final-seed{seed}", params["learning_rate"], params["batch_size"], seed, f"final-seed{seed}", epochs)
    trainer = make_trainer(enc, args)
    trainer.train()
    metrics = trainer.evaluate(enc["test"])
    trainer.save_model(f"./results/{timestamp}/final-seed{seed}")
    wandb.finish()
    return metrics


# first find best hyperparams, then use these to train and evaluate model
def train_model(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    study, enc = inspect_hyper_params(args, timestamp)
    results = final_run(args.seed, study.best_params, enc, timestamp, args.epochs)
    print(results)

REPO = "jorggg/bio"
#device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
def choose_threshold(args):
    if os.path.exists(args.enc_split_path):
        enc = load_splits(args.enc_split_path)
    else:
        enc = build_splits(args.tb_data_path, args.enc_split_path, args.seed)

    model = AutoModelForTokenClassification.from_pretrained(REPO)
    tokenizer = AutoTokenizer.from_pretrained(REPO)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="results/tmp_eval", per_device_eval_batch_size=64, report_to="none"),
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    print(trainer.evaluate(enc["dev"], metric_key_prefix="dev"))

    pd, yd = event_probs(trainer, enc["dev"])
    test_t = {t: precision_recall_fscore_support(yd, pd >= t, average="macro", zero_division=0)[2] for t in np.arange(0.05, 0.91, 0.05)}
    print(test_t)
    t_star = max(test_t, key=test_t.get)

    pt, yt = event_probs(trainer, enc["test"])
    print(t_star, precision_recall_fscore_support(yt, pt >= t_star, average="macro", zero_division=0)[:3])
        

def event_probs(trainer, ds):
    out = trainer.predict(ds)
    mask = out.label_ids != -100
    p = torch.softmax(torch.tensor(out.predictions), -1)[..., 1].numpy()
    return p[mask], out.label_ids[mask]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--tb_data_path", type=str, default="data/timebank_1_2/data/timeml")
    parser.add_argument("--enc_split_path", type=str, default="data/bio_splits")

    args = parser.parse_args()
    train_model(args)
    #choose_threshold(args)