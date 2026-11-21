
# TO DO implement evnt retrieval
def retrieve_examples(vector_store, k, query, mode="Std_RAG"):
    retriever = vector_store.as_retriever(search_kwargs={"k": k}) # number of documents to look up
    return retriever.invoke(query)