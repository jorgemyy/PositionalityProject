__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import os
import pandas as pd

from langchain_chroma import Chroma
from langchain_core.documents import Document

BATCH_SIZE = 50

def build_vectorstore(lookup_sents: list, db_location: str , embeddings):
    #specify databse location
    add_documents = not os.path.exists(db_location)

    #add docs to database
    if add_documents:
        print("Finding documents")
        documents = [] 
        ids = []

        for i, sent in enumerate(lookup_sents):
            document = Document(
                page_content=sent, 
                metadata={"idx": i})
            documents.append(document)
            ids.append(str(i))
        print(f"Documents saved to {db_location}")

    # create vector store
    vector_store = Chroma(
        collection_name = "few_shot_examples",
        persist_directory=db_location,
        embedding_function=embeddings
    )

    if add_documents:
        print("Adding documents to vector store")
        batch_size = BATCH_SIZE
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            vector_store.add_documents(documents=batch, ids=batch_ids)
            print(f"Added {min(i+batch_size, len(documents))}/{len(documents)} documents")

    return vector_store