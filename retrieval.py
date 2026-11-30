
def retrieve_examples(vector_store, k, query, source_sents, mode="Std RAG", cluster_dicts = None):
    retrieved_sentences = []
    retrieved_indices = []
    retrieved_clusters = {}
    seen = set()

    retriever = vector_store.as_retriever(search_kwargs={"k": k}) # number of documents to look up
    retrieved = retriever.invoke(query)

    if mode == "Evnt RAG" and cluster_dicts:
        cluster_to_sent, sent_to_cluster, sent_id_to_sent = cluster_dicts
    else:
        cluster_to_sent = sent_to_cluster = sent_id_to_sent = {}

    def add(idx, label):
        if idx in seen or len(retrieved_indices) >= k:
            return
        seen.add(idx)
        retrieved_indices.append(idx)
        retrieved_clusters.setdefault(label, []).append(idx)
        retrieved_sentences.append(source_sents[idx])

    for r in retrieved:
        if len(retrieved_indices) >= k:
            break
        sid = r.metadata["idx"]
        assert r.page_content == source_sents[sid]
            
        if sid in seen:
            continue
        
        if sid in sent_to_cluster:
            assert r.page_content.replace(" ", "") == sent_id_to_sent[sid].replace(" ", "")

            c = max(sent_to_cluster[sid], key=lambda c: len(cluster_to_sent[c])) # choose cluster with most events
            member_ids = cluster_to_sent[c]
            for m in member_ids:
                add(m, c)

        else:
            add(sid, "Solo")
    
    assert len(retrieved_sentences) == len(retrieved_indices)
    assert len(retrieved_sentences) == k

    return retrieved_sentences, retrieved_indices, retrieved_clusters