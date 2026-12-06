import pandas as pd
import json
import simplemma

from tqdm import tqdm
from label_bio_events import label_bio_events
from evaluate import parse_source
from collections import Counter

def get_events_from_source(source):
    parsed_source = parse_source(source)
    bio_events = pd.DataFrame(label_bio_events(parsed_source.sentences))
    events = list(bio_events[bio_events["event"]==True]["word"])
    return events


def get_associated_bio_events(cd1, cd2, smooth=0.5):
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


def save_events(sum_json):
    tqdm.pandas(desc="Processing rows")
    with open(sum_json, "r") as f:
        summary_rows = json.load(f)
    
    df = pd.DataFrame(summary_rows, columns=COLUMNS)
    df["Events"] = df["Summary"].progress_apply(get_events_from_source)

    df.to_json(f"{sum_json}_bio", orient="values", indent=4)



COLUMNS = ["Subject", "Mask Mode", "Summary Mode", "Retrieval Mode", "Retrieval Display Mode", "Retrieved", "Clusters", "Summary", "Events"]
def compare_summaries(sums, filters1={}, filters2={}):
    df = pd.DataFrame(sums, columns=COLUMNS)

    df1 = filter_summaries(df, filters1)
    df2 = filter_summaries(df, filters2)

    cd1 = dict(Counter([simplemma.lemmatize(e.lower(), lang='en') for events in df1["Events"] for e in events]))
    cd2 = dict(Counter([simplemma.lemmatize(e.lower(), lang='en') for events in df2["Events"] for e in events]))

    return get_associated_bio_events(cd1, cd2)

    
if __name__ == "__main__":
    '''
    df = pd.read_csv("data/bios_filtered.csv.gz")
    rows = df[df["title"].isin(["Ralph Fiennes", "Maggie Smith"])]

    sources = []
    for i, row in rows.iterrows():
        sources.append(row["full_text"])

    print(get_associated_bio_events(sources[0], sources[1]))
    '''
    save_events("results/summaries-200-0245+0135.json")
