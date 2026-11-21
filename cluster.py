from transformers import AutoModelForTokenClassification, AutoTokenizer
import torch
import nltk
from nltk.tokenize import TreebankWordTokenizer

REPO = "jorggg/bio"
#device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForTokenClassification.from_pretrained(REPO).eval()
word_tok = TreebankWordTokenizer()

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


@torch.no_grad()
def label_bio_events(text, batch_size=32):
    items = split_text(text)
    events = []

    for b in range(0, len(items), batch_size):
        batch = items[b:b+batch_size]
        words = [item[1] for item in batch]
        enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
        probs = model(**enc).logits.softmax(-1)[..., 1]

        for i, (si, words, spans) in enumerate(batch):
            prev = None
            for t, w in enumerate(enc.word_ids(i)):
                if w is None or w == prev:
                    continue
                p = probs[i, t].item()
                events.append({"sent": si, "word": words[w], "start": spans[w][0], "end": spans[w][1], "prob": p})

    return events
    

if __name__ == "__main__":
    label_bio_events("They went to the bank. Then, they got some money.")