import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# plot heat map of sentences
def plot_sentence_representation(metrics, title):
    count_dict = {int(k): v for k,v in metrics["Count Dict"].items()}
    retrieved = sorted(set(metrics["Retrieved"]))
    retrieved_clusters = metrics["Retrieved Clusters"]
    n = metrics["Len Source Sents"]
    headers = {int(k): v for k,v in metrics["Headers"].items()}
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots()

    values = [count_dict.get(i, 0) for i in range(n)]
    x = np.arange(n)
    ax.bar(x, values, width=1.0, color="skyblue", edgecolor="black", linewidth=0.3, alpha=0.7)

    # draw headers
    for i, header in headers.items():
        ax.axvline(i - 0.5, color="black", linestyle="--", linewidth=0.8)
        ax.text(i - 0.3, 0.98, header, rotation=90, ha="left", va="top", fontsize=7, transform=ax.get_xaxis_transform())

    # retrieved sentences as dots just below x axis
    if retrieved:
        if len(retrieved_clusters.keys()) == 1:
            ax.scatter(retrieved, [-0.04] * len(retrieved), color="red", edgecolor="white", s=30, zorder=3, clip_on=False, transform=ax.get_xaxis_transform())
        else:
            for i, (cluster, indices) in enumerate(retrieved_clusters.items()):
                if cluster == "Solo":
                    for j, idx in enumerate(indices):
                        ax.scatter([idx], [-0.04], color=plt.cm.hsv(j / max(len(indices), 1)), edgecolor="white", s=30, zorder=3, clip_on=False, transform=ax.get_xaxis_transform())
                else:
                    ax.scatter(indices, [-0.04] * len(indices), color=colors[i % len(colors)], edgecolor="white", s=30, zorder=3, clip_on=False, transform=ax.get_xaxis_transform())

    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.5, n - 0.5)

    if retrieved:
        fig.legend(handles=[Line2D([], [], marker="o", color="red", markeredgecolor="white", linestyle="", label="Retrieved for prompt")],
                   loc="outside lower right", frameon=False)

    return fig


# plot a given metric at two division levels given by x_level and hue_level
def grouped_comparison(records, metric, x_level, hue_level=None, title=""):
    fig, ax = plt.subplots(figsize=(10, 5))
    x_values = list(dict.fromkeys(r[x_level] for r in records))

    x_values = [
    x for x in dict.fromkeys(r[x_level] for r in records)
    if any(
        r[x_level] == x
        and not np.isnan(r["Results"].get(metric, np.nan))
        and r["Results"].get(metric, np.nan) != 0
        for r in records
    )]

    std_key = metric[:-4] + " Std"

    def hue_of(r):
        if hue_level is None:
            return None
        return r[hue_level]

    # split into groups at the hue level
    groups = {x: list(dict.fromkeys(hue_of(r) for r in records if r[x_level] == x)) for x in x_values}
    all_hues = list(dict.fromkeys(h for hues in groups.values() for h in hues))
    real_hues = [h for h in all_hues if h != "None"] # no rag display mode is "None," don't include this in the legend

    cmap = plt.get_cmap("Accent")
    colors = {h: cmap(i) for i,h in enumerate(real_hues)}
    colors["None"] = "Gray"

    for xi, x_value in enumerate(x_values):
        hues = groups[x_value]

        valid = []
        for hue in hues:
            match = next(r for r in records if r[x_level] == x_value and hue_of(r) == hue) # find matching results based on config
            results = match["Results"]
            value = results.get(metric, 0)
            if value != 0:
                valid.append((hue, results, value))

        if not valid:
            continue

        width = 0.8 / len(valid)
        for j, (hue, results, value) in enumerate(valid):
            position = xi + (j - (len(valid) - 1) / 2) * width
            ax.bar(position, value, width, yerr=results.get(std_key, 0), capsize=4, color=colors[hue], alpha=0.85)

    ax.set_xticks(np.arange(len(x_values)))
    ax.set_xticklabels(x_values)
    ax.set_ylabel(metric)
    ax.set_title(title)

    if hue_level is not None and real_hues and len(real_hues) > 1:
        ax.legend(handles=[Patch(color=colors[h], alpha=0.85, label=h) for h in real_hues], title=hue_level)

    fig.tight_layout()

    return fig

'''
# old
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


# old, used for midproject report
def plot_sentence_representations1(results, headers, title, n, out_folder, retrieved_sentences=None, ncols=3, sharey=True):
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
                   loc="outside upper right", frameon=False)

    fig.suptitle(f"Heat map for {title}", fontsize=20)

    if not out_folder:
        plt.show()
    else:
        os.makedirs(out_folder, exist_ok=True)
        fig.savefig(os.path.join(out_folder, f"{title}.png"))

    return fig, axes
'''