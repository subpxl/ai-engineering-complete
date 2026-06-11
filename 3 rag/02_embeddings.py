"""
02_embeddings.py

Goal:
- Convert chunks into vector embeddings
- Understand embedding dimensions
- Measure semantic similarity

Install:
pip install sentence-transformers numpy
"""
from sentence_transformers import SentenceTransformer

import numpy as np


class EmbeddngGenerator:
    def __init__(self,
                  model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def embed_document(self, chunks):
        return self.model.encode(chunks)
    
    def embed_query(self, query):
        return self.model.encode([query])[0]
    
    @staticmethod
    def cosine_similarity(vec1, vec2):
        vec1 =np.array(vec1)
        vec2 = np.array(vec2)

        return np.dot(vec1,vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
    

def main():
    chunks = [
        "Alice was beginning to get very tired of sitting by her sister on the bank.",
        "So she was considering in her own mind whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies.",
        "Suddenly a White Rabbit with pink eyes ran close by her."
    ]

    embedding_generator = EmbeddngGenerator()

    chunk_embeddings = embedding_generator.embed_document(chunks)

    print(f"Embedding Dimension: {len(chunk_embeddings[0])}")
    
    print("\nEmbedding Shape:")
    print(chunk_embeddings.shape)

    query = "What did Alice see?"
    query_embedding = embedding_generator.embed_query(query)
    print("\nSimilarity Scores")
    print("-" * 50)
    similarities = [embedding_generator.cosine_similarity(query_embedding, chunk_emb) for chunk_emb in chunk_embeddings]
    
    for chunk,embedding in zip(chunks,chunk_embeddings):

        score = embedding_generator.cosine_similarity(
            query_embedding, embedding)
        
        print(f"Chunk: {chunk[:50]}... | Similarity Score: {score:.4f}")

if __name__ == "__main__":
    main()