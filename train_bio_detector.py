import optuna
import wandb
import gc
import torch
import argparse
from sklearn.metrics import precision_recall_fscore_support
from transformers import DataCollatorForTokenClassification, AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments, set_seed
from datasets import load_dataset, DatasetDict, Dataset

MODEL = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
collator = DataCollatorForTokenClassification(tokenizer)
wandb.login()

def wikibio_sentences(positive=("EVENT",)):
    df = load_dataset("marco-stranisci/wikibio", split="train").to_pandas()
    df = df[df["token"].notna() & (df["token"].str.strip() != "")]
    df["is_event"] = df["label"].isin(positive).astype(int)
    df["doc"] = (df["sentence"].diff() < 0).cumsum()
    return Dataset.from_list([
        {"tokens": g["token"].tolist(), "labels": g["is_event"].tolist()}
        for _, g in df.groupby(["doc", "sentence"], sort=False)
    ])

def build_splits(seed=42):
    ds = wikibio_sentences()

    a = ds.train_test_split(test_size=0.4, seed=seed)
    b = a["test"].train_test_split(test_size=0.5, seed=seed)
    ds_splits = DatasetDict({
        "train": a["train"],
        "test": b["train"],
        "dev": b["test"]
    })

    def encode(batch):
        enc = tokenizer(batch["tokens"], is_split_into_words=True,
                        truncation=True, max_length=128)
        all_labels = []
        for i, word_labels in enumerate(batch["labels"]):
            prev, out = None, []
            for w in enc.word_ids(i):
                out.append(-100 if (w is None or w == prev) else word_labels[w])
                prev = w
            all_labels.append(out)
        enc["labels"] = all_labels
        return enc

    enc = ds_splits.map(encode, batched=True, remove_columns=ds_splits["train"].column_names)
    return ds_splits, enc


def compute_metrics(p):                                
    logits, labels = p
    preds, mask = logits.argmax(-1), labels != -100
    pr, rc, f1, _ = precision_recall_fscore_support(
        labels[mask], preds[mask], average="binary", pos_label=1)
    return {"precision": pr, "recall": rc, "f1": f1}


# factories for training

def new_model():
    return AutoModelForTokenClassification.from_pretrained(MODEL, num_labels=2)

def make_args(out_dir, lr, bs, seed, run_name, epochs=5):
    return TrainingArguments(
        output_dir=out_dir, eval_strategy="epoch", save_strategy="epoch",
        learning_rate=lr, per_device_train_batch_size=bs,
        per_device_eval_batch_size=64, num_train_epochs=epochs,
        weight_decay=0.01, logging_steps=10, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1",
        greater_is_better=True, report_to="wandb", run_name=run_name, seed=seed)

def make_trainer(enc, args):
    set_seed(args.seed)
    return Trainer(model=new_model(), args=args, train_dataset=enc["train"],
                   eval_dataset=enc["dev"], data_collator=collator,
                   processing_class=tokenizer,
                   compute_metrics=compute_metrics)

def make_objective(enc, epochs):
    def objective(trial):
        lr = trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True)
        bs = trial.suggest_categorical("batch_size", [8, 16, 32])
        args = make_args(f"./results/trial_{trial.number}", lr, bs, 42, f"trial-{trial.number}", epochs)
        trainer = make_trainer(enc, args)
        trainer.train()
        f1 = trainer.evaluate()["eval_f1"]
        wandb.finish()
        del trainer; gc.collect(); torch.cuda.empty_cache()
        return f1
    return objective



def inspect_hyper_params(args):
    raw, enc = build_splits()
    study = optuna.create_study(direction="maximize")
    study.optimize(make_objective(enc, args.epochs), n_trials=args.n_trials)
    print(study.best_params, study.best_value)
    print(study.trials_dataframe())
    return study, raw, enc


def final_run(seed, params, enc, epochs=5):
    args = make_args(f"./final/seed{seed}", params["learning_rate"], params["batch_size"], seed, f"final-seed{seed}", epochs)
    trainer = make_trainer(enc, args)
    trainer.train()
    metrics = trainer.evaluate(enc["test"])
    trainer.save_model(f"./final/seed{seed}/best")
    wandb.finish()
    return metrics


def train_model(args):
    study, raw, enc = inspect_hyper_params(args)
    results = final_run(args.seed, study.best_params, enc, args.epochs)
    for m in ["test_precision", "test_recall", "test_f1"]:
        v = results[m]
        print(f"{m}: {v:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_trials", type=int, default=10)

    args = parser.parse_args()
    train_model(args)