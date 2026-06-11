"""
03_vector_store.py

Goal:
- Create embeddings
- Store them in FAISS
- Search similar documents

Install:
pip install faiss-cpu sentence-transformers numpy
"""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(
            self,
            model_name='sentence-transformers/all-MiniLM-L6-v2',
    ):
        
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []

    def add_documents(self, documents):
        self.documents.extend(documents)
        
        embeddings = self.model.encode(documents)

        if self.index is None:
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
        embeddings = np.array(embeddings).astype('float32')        

        dimensions = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimensions)
        self.index.add(embeddings)

        print(f"indexed {len(documents)} documents. Total documents: {len(self.documents)}")

    def search(self, query, top_k=3):


        query_embedding = self.model.encode([query]).astype('float32')

        query_embedding = np.array(query_embedding)

        distances,indices = self.index.search(query_embedding, top_k)
        results = []

        for rank, idx in enumerate(indices[0]):
            results.append({
                "rank":rank+1,
                "document":self.documents[idx],
                "distance":float(distances[0][rank])    
            })
        return results
    
def main():

    documents = [
        "Alice was beginning to get very tired of sitting by her sister on the bank.",
        "So she was considering in her own mind whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies.",
        "Suddenly a White Rabbit with pink eyes ran close by her."
    ]

    vector_store = VectorStore()

    vector_store.add_documents(documents)

    query = "What did Alice see?"
    results = vector_store.search(query, top_k=2)

    print("\nSearch Results:")
    print("-" * 50)
    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Document: {result['document']}")
        print(f"Distance: {result['distance']:.4f}")
        print("-" * 50)

if __name__ == "__main__":
    main()