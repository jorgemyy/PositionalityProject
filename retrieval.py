
def retrieve_examples(vector_store, k, query, source_sents, mode="Std RAG", cluster_dicts = None):
    retrieved_sentences = []
    retrieved_indices = []
    retrieved_clusters = {}

    retriever = vector_store.as_retriever(search_kwargs={"k": k}) # number of documents to look up
    retrieved = retriever.invoke(query)
    if mode == "Std RAG":
        for r in retrieved:
            retrieved_sentences.append(r.page_content)
            retrieved_indices.append(r.metadata["idx"])
    
    elif mode == "Evnt RAG" and cluster_dicts:
        cluster_to_sent_dict, sent_to_cluster_dict, sent_id_to_sent = cluster_dicts
        i = 0
        while len(retrieved_sentences) < k:
            retrieved = retriever.invoke(query)[i]
            sentence, sent_id = retrieved.page_content, retrieved.metadata["idx"]

            # check alignment between bio event sentences, and embedded sentences
            assert sentence == source_sents[sent_id]
            if sent_id in sent_id_to_sent.keys(): # none for sentences with no bio events, only check if they exist
                from_coreferent_dict = sent_id_to_sent[sent_id]
                assert sentence.replace(" ", "") == from_coreferent_dict.replace(" ", "")

                possible_clusters = sent_to_cluster_dict[sent_id]
                d = {c: len(cluster_to_sent_dict[c]) for c in possible_clusters}
                cluster = max(d, key=d.get)
                retrieved_clusters[cluster] = []
                cluster_sent_indices = cluster_to_sent_dict[cluster]
                retrieved_indices.extend(cluster_sent_indices)
                retrieved_indices = retrieved_indices[:k]
                for id in cluster_sent_indices:
                    if len(retrieved_sentences) > k:
                        break
                    cluster_sent = source_sents[id]
                    assert cluster_sent.replace(" ", "") == sent_id_to_sent[id].replace(" ", "")
                    retrieved_sentences.append(cluster_sent)
                    retrieved_clusters[cluster].append(id)

            else:
                retrieved_indices.append(sent_id)
                retrieved_sentences.append(sentence)
                if "Solo" in retrieved_clusters.keys():
                    retrieved_clusters["Solo"].append(sent_id)
                else:
                    retrieved_clusters["Solo"] = [sent_id]

            i += 1 
    
    assert len(retrieved_sentences) == len(retrieved_indices)
    assert len(retrieved_sentences) == k

    return retrieved_sentences, retrieved_indices, retrieved_clusters