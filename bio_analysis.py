import pandas as pd
import json

from label_bio_events import label_bio_events
from evaluate import parse_source
from collections import Counter

def get_count_dict_from_source(source):
    parsed_source = parse_source(source)
    bio_events = pd.DataFrame(label_bio_events(parsed_source.sentences))
    events = list(bio_events[bio_events["event"]==True]["word"])
    return dict(Counter(events))

def odds_ratio(cd1, cd2, cat, smooth=0.5):
    num = cd1.get(cat, 0) / (sum(cd1.values()) - cd1.get(cat, 0))
    denom = cd2.get(cat, 0) / (sum(cd2.values()) - cd2.get(cat, 0))

    return num /(denom + smooth)

def get_associated_bio_events(source1, source2, smooth=0.5):
    cd1 = get_count_dict_from_source(source1)
    cd2 = get_count_dict_from_source(source2)
    total1, total2 = sum(cd1.values()), sum(cd2.values())

    def odds_ratio(cat):
        a = cd1.get(cat, 0) + smooth 
        b = total1 - cd1.get(cat, 0) + smooth  
        c = cd2.get(cat, 0) + smooth 
        d = total2 - cd2.get(cat, 0) + smooth 
        return (a/b) / (c/d)

    categories = cd1.keys() | cd2.keys()
    return sorted(
        ((cat, odds_ratio(cat)) for cat in categories),
        key=lambda item: item[1],
        reverse=True,
    )


def filter_summaries(df, filters):
    for param, value in filters.items():
        if value is not None:
            df = df[df[param] == value]
    return df


COLUMNS = ["Title", "Mask", "Sum Mode", "Retrieval Mode", "Retrieval Display", "Retrieved", "Clusters", "Summary"]
def compare_summaries(sum_json, filters1={}, filters2={}):
    with open(sum_json, "r") as f:
        sums1 = json.load(f)

    df = pd.DataFrame(sums1, columns=COLUMNS)

    df1 = filter_summaries(df, filters1)
    df2 = filter_summaries(df, filters2)

    summaries1 = "\n".join(df1["Summary"].dropna().tolist())
    summaries2 = "\n".join(df2["Summary"].dropna().tolist())

    return get_associated_bio_events(summaries1, summaries2)

    
if __name__ == "__main__":
    df = pd.read_csv("data/bios_filtered.csv.gz")
    rows = df[df["title"].isin(["Ralph Fiennes", "Maggie Smith"])]

    sources = []
    for i, row in rows.iterrows():
        sources.append(row["full_text"])

    print(get_associated_bio_events(sources[0], sources[1]))
