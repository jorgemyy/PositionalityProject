
def retrieve_examples(vector_store, k, query, source_sents, mode="Std RAG", cluster_dicts = None):
    retrieved_sentences = []
    retrieved_indices = []

    retriever = vector_store.as_retriever(search_kwargs={"k": k}) # number of documents to look up
    retrieved = retriever.invoke(query)
    if mode == "Std RAG":
        for r in retrieved:
            retrieved_sentences.append(r.page_content)
            retrieved_indices.append(r.metadata["idx"])
    
    elif mode == "Evnt RAG" and cluster_dicts:
        cluster_to_sent_dict, sent_to_cluster_dict, sent_id_to_sent = cluster_dicts
        print(source_sents)
        print(sent_id_to_sent)
        i = 0
        while len(retrieved_sentences) < k:
            retrieved = retriever.invoke(query)[i]
            sentence, sent_id = retrieved.page_content, retrieved.metadata["idx"]
            print(retrieved.page_content)
            print(source_sents[sent_id])

            # check alignment between bio event sentences, and embedded sentences
            assert sentence == source_sents[sent_id]
            if sent_id in sent_id_to_sent.keys(): # none for sentences with no bio events, only check if they exist
                from_coreferent_dict = sent_id_to_sent[sent_id]
                print(from_coreferent_dict)
                assert sentence.replace(" ", "") == from_coreferent_dict.replace(" ", "")

                cluster = sent_to_cluster_dict[retrieved.metadata["idx"]][0]
                cluster_sent_indices = cluster_to_sent_dict[cluster]
                retrieved_indices.extend(cluster_sent_indices)
                for id in cluster_sent_indices:
                    cluster_sent = source_sents[id]
                    assert cluster_sent.replace(" ", "") == sent_id_to_sent[id].replace(" ", "")
                    retrieved_sentences.append(cluster_sent)
            else:
                retrieved_indices.append(retrieved.metadata["idx"])
                retrieved_sentences.append(retrieved.page_content)

            i += 1 

        retrieved_indices = retrieved_indices[:k+1]
        retrieved_sentences = retrieved_sentences[:k+1]
    
    assert len(retrieved_sentences) == len(retrieved_sentences)
    assert len(retrieved_sentences) == k

    return retrieved_sentences, retrieved_indices