import pandas as pd
import numpy as np
import argparse
import json
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def cluster(coref_scored_file, threshold=0.5, method="average"):
    df = pd.read_csv(coref_scored_file)
    ids = sorted(set(df.iloc[:,0]) | set(df.iloc[:,1]), key=lambda u: int(u.split('-')[0])*100+int(u.split('-')[1]))

    n = len(ids)
    if n == 1:
        return {ids[0]: 1}
    event_id_to_cluster = {e: i for i, e in enumerate(ids)}

    dists = np.ones((n,n))
    sent_id_to_sent = {}
    for i, row in df.iterrows():
        evt1, evt2, sent1, _, _, sent2, _, _, score = row

        sent_id_to_sent[int(evt1.split('-')[0])] = sent1
        sent_id_to_sent[int(evt2.split('-')[0])] = sent2

        i, j = event_id_to_cluster[evt1], event_id_to_cluster[evt2]

        if sent1 == sent2: # do not merge events in the same sentence
            dists[i,j] = 1000
            dists[j,i] = 1000
            continue

        dists[i,j] = 1 - score # distance is 1 minus coreferent prob
        dists[j,i] = 1 - score

    np.fill_diagonal(dists, 0.0)
    Z = linkage(squareform(dists, checks=False), method=method)
    labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
    cluster_to_sent_dict = {int(label): [] for label in labels}
    sent_to_cluster_dict = {int(id.split('-')[0]): [] for id in ids}
    for id, label in zip(ids, labels):
        sent_id = int(id.split('-')[0])
        cluster_to_sent_dict[int(label)].append(sent_id)
        sent_to_cluster_dict[sent_id].append(int(label))
  
    return (cluster_to_sent_dict, sent_to_cluster_dict, sent_id_to_sent)


def id_key(e):
    return tuple(int(x) for x in e.split("-"))


def inspect(cluster_to_sent_dict):
    lengths = []
    singletons = []
    non_singletons = []
    for v in cluster_to_sent_dict.values():
        lengths.append(len(v))
        if len(v) == 1:
            singletons.append(v[0])
        else:
            non_singletons.extend(v)
    num_singletons = len(singletons)
    num_events = sum(lengths)
    num_clusters = len(lengths)
    num_sentences = max(max(singletons), max(non_singletons))
    print(f"Num events: {num_events}")
    print(f"Num sentences: {num_sentences}")
    print(f"Num clusters: {num_clusters}")
    print(f"Singletons: {num_singletons}")
    print(f"Avg length: {num_events/num_clusters}")
    print(f"Max length: {max(lengths)}")
    print(f"Percent events in non-singletons: {100 * len(non_singletons) / num_events}")
    print(f"Percent sentences in non-singletons: {100 * ((len(set(non_singletons))) / num_sentences)}")
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--coref_scored_file", type=str)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--method", type=str, default="average")
    parser.add_argument("--cluster_file", type=str)

    args = parser.parse_args()

    if args.cluster_file:
        with open(args.cluster_file, "r") as f:
            cluster_dicts = json.load(f)
    
    #inspect(cluster_dicts[0])

    for tau in [0.1, 0.3, 0.5]:
        c = cluster(args.coref_scored_file, tau, args.method)
        #print(c[0])
        #print(c[1])
        inspect(c[0])
    
