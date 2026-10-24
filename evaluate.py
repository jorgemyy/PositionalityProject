import os
import matplotlib.pyplot as plt
import nltk
import re
import math
import numpy as np
from matplotlib.lines import Line2D

MAIN_HEADER_RE = re.compile(r"(?<!=)==[^=\n]+==(?!=)")

def get_most_represented_source_sentences(summary_sents, source_sents, vs, count_dict, nli_model, embeddings, k, threshold=0.5):
    pairs = []
    owners = [] # summary_idx, source_idx
    # find k most similar to reduce cost, because most entailments will also be semantically similar
    if k:
        print("Embedding summary")
        query_vecs = embeddings.embed_documents(summary_sents)  
        print("Embedded summary")
        pairs, owners = [], []
        for s_idx, vec in enumerate(query_vecs):
            for doc in vs.similarity_search_by_vector(vec, k=k):
                pairs.append((doc.page_content, summary_sents[s_idx]))
                owners.append((s_idx, doc.metadata["idx"]))
    else:
        pairs = [(src, summ) for summ in summary_sents for src in source_sents]
        owners = [(s, i) for s in range(len(summary_sents)) for i in range(len(source_sents))]

    print("Predicting entailments")
    scores = nli_model.predict(pairs)[:, 1]
    print("Predicted entailments")
    
    candidates = {i: {} for i in range(len(summary_sents))}
    for (sum_idx, src_idx), score in zip(owners, scores):
        candidates[sum_idx][src_idx] = float(score)

    attributions = []
    unattributed_count = 0

    for sum_idx, sum_sent in enumerate(summary_sents):
        cands = candidates[sum_idx]

        if not cands:  # retriever returned nothing
            unattributed_count += 1
            attributions.append((sum_sent, None, 0.0))
            continue

        best_idx = max(cands, key=cands.get)
        best_score = cands[best_idx]

        if best_score >= threshold:
            count_dict[best_idx] = count_dict.get(best_idx, 0) + 1
            attributions.append((sum_sent, best_idx, best_score))
        else:
            unattributed_count += 1
            attributions.append((sum_sent, None, best_score))

    return count_dict, attributions, unattributed_count


def plot_histogram(count_dict, title, out_folder):
    plt.bar(count_dict.keys(), count_dict.values(), color='skyblue', edgecolor='black', alpha=0.7)

    plt.title(f"Heat map for {title}")
    plt.xlabel('Source Sentences')
    plt.ylabel('Frequency (Count)')

    if not out_folder:
        plt.show()
    else:
        path = os.path.join(out_folder, f"out_plot.png")
        plt.savefig(path)



def plot_sentence_representation(results, headers, title, n, out_folder, retrieved_sentences=None, ncols=3, sharey=True):
    count_dicts = [r["Count Dict"] for r in results]
    prompt_names = [r["Prompt"] for r in results]
   
    if retrieved_sentences is None:
        retrieved_sentences = [None] * len(count_dicts)

    k = len(count_dicts)
    nrows = math.ceil(k / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3 * nrows), sharex=True, sharey=sharey, squeeze=False, layout="constrained")
    flat = axes.ravel()

    any_retrieved = False
    x = np.arange(n)
    for ax, counts, label, retrieved in zip(flat, count_dicts, prompt_names, retrieved_sentences):
        values = [counts.get(i, 0) for i in range(n)]
        ax.bar(x, values, width=1.0, color="skyblue", edgecolor="black", linewidth=0.3, alpha=0.7)

        for i, header in headers.items():
            ax.axvline(i - 0.5, color="black", linestyle="--", linewidth=0.8)
            ax.text(i - 0.3, 0.98, header, rotation=90, ha="left", va="top", fontsize=7, transform=ax.get_xaxis_transform())

        # retrieved sentences as red dots just below this panel's axis
        if retrieved:
            any_retrieved = True
            hit_idx = sorted({r.metadata["idx"] for r in retrieved})
            ax.scatter(hit_idx, [-0.04] * len(hit_idx), color="red", edgecolor="white", s=30, zorder=3, clip_on=False, transform=ax.get_xaxis_transform())

        ax.set_title(label, fontsize=10)
        ax.set_xlim(-0.5, n - 0.5)

    # hide unused panels (e.g. 7 plots in a 3x3 grid)
    for ax in flat[k:]:
        ax.set_visible(False)

    # label only the outer axes
    for ax in axes[-1, :]:
        ax.set_xlabel("Sentence index")
    for ax in axes[:, 0]:
        ax.set_ylabel("Count")

    if any_retrieved:
        fig.legend(handles=[Line2D([], [], marker="o", color="red", markeredgecolor="white",
                                   linestyle="", label="Retrieved for prompt")],
                   loc="outside lower right", frameon=False)

    fig.suptitle(f"Heat map for {title}", fontsize=20)

    if not out_folder:
        plt.show()
    else:
        os.makedirs(out_folder, exist_ok=True)
        fig.savefig(os.path.join(out_folder, f"{title}.png"))

    return fig, axes