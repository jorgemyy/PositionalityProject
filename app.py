import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from graphs import plot_sentence_representation, grouped_comparison
from bio_analysis import compare_summaries

LEVELS = ["Subject", "Mask Mode", "Summary Mode", "Retrieval Mode", "Retrieval Display Mode"]

st.set_page_config(page_title="Summary attribution viewer", layout="wide")

@st.cache_data
def parse(raw: bytes):
    return json.loads(raw)

upload = st.sidebar.file_uploader("Results JSON", type="json")

try:
    data = parse(upload.getvalue())
except (OSError, ValueError) as err:
    st.error(f"Could not load results: {err}")
    st.stop()

sum_uploads = st.sidebar.file_uploader("Summary JSON", type="json", accept_multiple_files=True)
if len(sum_uploads) > 2:
    st.sidebar.warning("Only the first 2 files will be used.")
    sum_uploads = sum_uploads[:2]

try:
    sums = [parse(s.getvalue()) for s in sum_uploads]
except (OSError, ValueError) as err:
    st.error(f"Could not load results: {err}")
    st.stop()

# output sentence attribution tab
PER_ROW = 3
MAX_PANELS = 12
def sentence_attribution():
    st.header("Compare Sentence Representations")

    n_panels = int(st.sidebar.number_input("Configurations to compare", min_value=1, max_value=MAX_PANELS, value=1))
    for row in range(0, n_panels, PER_ROW):
        for j, col in enumerate(st.columns(min(PER_ROW, n_panels - row))):
            i = row + j
            with col:
                path, leaf = pick(data, f"panel{i}")
                if isinstance(leaf, dict) and "Results" in leaf:
                    title = "/".join(path)
                    show_sentence_representation(leaf, title)
                else:
                    st.info("No results at this selection.")


# allow the user to define the path through the nested dictionaries
def pick(node, key):
    path = []
    while isinstance(node, dict) and "Results" not in node:
        d = len(path)
        label = LEVELS[d]
        choice = st.selectbox(label, list(node), key=f"{key}_{'_'.join(path)}")
        path.append(choice)
        node = node[choice]

        # there is no diplay mode for no rag
        if choice == "No RAG":
            path.append("None")
            node = node["None"]

    return path, node


# output sentence representation, prompt, and df 
def show_sentence_representation(leaf, title):
    metrics = leaf["Results"]
    out = plot_sentence_representation(metrics, title)
    st.pyplot(out)
    plt.close("all")
    with st.expander("Results DF"): 
        st.dataframe(pd.Series(get_df_to_show(metrics), name="value").to_frame())
    if "Prompt" in leaf:
        with st.expander("Prompt (first 5,000 characters)"):
            st.text(leaf["Prompt"][:5000])


# consolidate averages and standard deviations into an expander df
def get_df_to_show(metrics):
    df_to_show = {}
    for k, v in metrics.items():
        if "Avg" in k:
            metric_name = k[:-4]
            df_to_show[k] = f"{round(v,3)} +/- {round(metrics[f"{metric_name} Std"],3)}"
    df_to_show["Len Source Sents"] = metrics["Len Source Sents"]
    return df_to_show


# Yield each result leaf and its experimental configuration
def iter_results(data):
    for subject, mask_dict in data.items():
        for mask, summary_dict in mask_dict.items():
            for summary, retrieval_dict in summary_dict.items():
                for retrieval, retrieval_data in retrieval_dict.items():
                    for display, leaf in retrieval_data.items():
                        if "Results" not in leaf:
                            continue

                        yield {
                            "Subject": subject,
                            "Mask Mode": mask,
                            "Summary Mode": summary,
                            "Retrieval Mode": retrieval,
                            "Retrieval Display Mode": display,
                            "Results": leaf["Results"]
                        }


records = list(iter_results(data))

# get order preserved sets of options from records
subjects = list(dict.fromkeys(r["Subject"] for r in records))
masked =  list(dict.fromkeys(r["Mask Mode"] for r in records))
summaries = list(dict.fromkeys(r["Summary Mode"] for r in records))
retrievals = list(dict.fromkeys(r["Retrieval Mode"] for r in records))
displays = list(dict.fromkeys(r["Retrieval Display Mode"] for r in records if r["Retrieval Display Mode"] != "None"))
metrics = list(sorted({k[:-4] for r in records for k in r["Results"] if "Avg" in k}))


# output metric comparison tab
def metric_comparisons():

    # VIEW 1: MASKING COMPARISON
    st.header("1. Effect of Header Masking")

    col1, col2, col3 = st.columns(3)

    with col1:
        subject = st.selectbox("Subject", subjects, key="mask_subject")

    with col2:
        summary = st.selectbox("Summary Mode", summaries, key="mask_summary")

    with col3:
        metric = st.selectbox("Metric", metrics, key="mask_metric")

    # Only use soft RAG or No RAG results
    soft_display = next((d for d in displays if "soft" in str(d).lower()), None)
    mask_records = [r for r in records if r["Subject"] == subject and r["Summary Mode"] == summary
        and (r["Retrieval Mode"] == "No RAG" or r["Retrieval Display Mode"] == soft_display)]

    out1 = grouped_comparison(mask_records, f"{metric} Avg", x_level="Mask Mode", hue_level="Retrieval Mode", title=f"{subject}/{summary}/{metric}: {" vs ".join(masked)}")
    st.pyplot(out1)

    st.divider()

    # VIEW 2: SUMMARY TYPE COMPARISON

    st.header("2. Effect of Summary Type")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        subject = st.selectbox("Subject", subjects, key="summary_subject")

    with col2:
        mask = st.selectbox("Mask Mode", masked, key="mask_retrieval")

    with col3:
        retrieval = st.selectbox("Retrieval Mode", retrievals, key="summary_retrieval")

    with col4:
        metric = st.selectbox("Metric", metrics, key="summary_metric")

    summary_records = [r for r in records if r["Subject"] == subject and r["Mask Mode"] == mask and r["Retrieval Mode"] == retrieval]

    out2 = grouped_comparison(summary_records, f"{metric} Avg", x_level="Summary Mode", hue_level="Retrieval Display Mode", title=f"{subject}/{retrieval}/{metric}: {" vs ".join(summaries)}")
    st.pyplot(out2)

    st.divider()

    # VIEW 3: RETRIEVAL STRATEGY COMPARISON

    st.header("3. Effect of Retrieval Strategy")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        subject = st.selectbox("Subject", subjects, key="retrieval_subject")

    with col2:
        mask = st.selectbox("Mask Mode", masked, key="summary_mask")

    with col3:
        summary = st.selectbox("Summary Mode", summaries, key="retrieval_summary")

    with col4:
        metric = st.selectbox("Metric", metrics, key="retrieval_metric")

    retrieval_records = [r for r in records if r["Subject"] == subject and r["Mask Mode"] == mask and r["Summary Mode"] == summary]

    out3 = grouped_comparison(retrieval_records, f"{metric} Avg", x_level="Retrieval Mode", hue_level="Retrieval Display Mode", title=f"{subject}/{summary}/{metric}: {" vs ".join(retrievals)}")
    st.pyplot(out3)


# compare across biographies for a given configuration
def bio_comparisons():
    st.header("Compare Biographies")

    col1, col2, col3 = st.columns(3)

    with col1:
        mask = st.selectbox("Mask Mode", masked, key="bio_mask")

    with col2:
        summary = st.selectbox("Summary Mode", summaries, key="bio_summary")

    with col3:
        retrieval = st.selectbox("Retrieval Mode", retrievals, key="bio_retrieval")

    # Display mode only applies to RAG
    if retrieval == "No RAG":
        display = "None"
    else:
        display = st.selectbox("Retrieval Display Mode", displays, key="bio_display")

    metric = st.selectbox("Metric", metrics, key="bio_metric")

    # Filter selected experimental configuration
    bio_records = [
        r for r in records
        if r["Mask Mode"] == mask
        and r["Summary Mode"] == summary
        and r["Retrieval Mode"] == retrieval
        and r["Retrieval Display Mode"] == display
    ]

    # Compare biographies along x-axis
    out = grouped_comparison(bio_records, f"{metric} Avg", x_level="Subject", hue_level="Retrieval Display Mode", title=f"{metric} Across Biographies")
    st.pyplot(out)


COLUMNS = ["Subject", "Mask Mode", "Summary Mode", "Retrieval Mode", "Retrieval Display Mode", "Retrieved", "Clusters", "Summary", "Events"]
def odds_ratio():
    st.header("Compare Odds Ratio")

    sums_rows = sums[0]
    if len(sums) > 1:
        sums_rows = sums_rows + sums[1]

    filters = []
    sr_df = pd.DataFrame(sums_rows, columns=COLUMNS)
    for i, c in enumerate(st.columns(2)):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            title = st.selectbox("Subject", set(sr_df["Subject"].dropna()), key=f"odds_subject{i}")

        with col2:
            mask = st.selectbox("Mask Mode", set(sr_df["Mask Mode"].dropna()), key=f"odds_mask{i}")

        with col3:
            summary = st.selectbox("Summary Mode", set(sr_df["Summary Mode"].dropna()), key=f"odds_summary{i}")

        with col4:
            retrieval = st.selectbox("Retrieval Mode", set(sr_df["Retrieval Mode"].dropna()), key=f"odds_retrieval{i}")

        # Display mode only applies to RAG
        if retrieval == "No RAG":
            display = "None"
        else:
            display = st.selectbox("Retrieval Display Mode", set(sr_df["Retrieval Display Mode"].dropna()), key=f"odds_display{i}")
    
        path = [title, mask, summary, retrieval, display]
        filters.append({level_name: level for level_name, level in zip(LEVELS, path)})

    results = pd.DataFrame(compare_summaries(sums_rows, filters[0], filters[1]), columns=["Event", "Odds Ratio"])

    head_tail = int(st.sidebar.number_input("Head/Tail", min_value=1, max_value=len(results) // 2, value=len(results) // 2))

    st.dataframe(pd.concat([results.head(head_tail), results.tail(head_tail)]))


tab1, tab2, tab3, tab4 = st.tabs([
    "Sentence Attribution",
    "Metric Comparisons",
    "Bio Comparisons",
    "Odds Ratio"
])

with tab1:
    sentence_attribution()

with tab2:
    metric_comparisons()

with tab3:
    bio_comparisons()

with tab4:
    odds_ratio()