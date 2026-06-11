"""
05_retriever.py

Goal:
- Build a Retriever abstraction
- Support similarity search
- Support MMR retrieval
- Return relevant documents

Install:
pip install sentence-transformers numpy
"""

from sentence_transformers import SentenceTransformer
import numpy as np

class Retriever:
    def __init__(
            self,
            documents,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        
        self.documents = documents

        self.model = SentenceTransformer(
            model_name
        )

        self.embeddings=self.model.encode(
            documents,
            normalize_embeddings=True
        )
    
    def similarity_search(
            self,
            query,
            top_k=3
    ):
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for idx in indices:

            results.append({
                "content":self.documents[idx],
                "score":float(scores[idx])
            })
        
        return results
    
    def mmr_search(
            self,
            query,
            top_k=3,
            lambda_param=0.7
    ):
        
        query_embedding=self.model.encode(
            query,
            normalize_embeddings=True
        )
        
        similarities=np.dot(
            self.embeddings,
            query_embedding
        )

        selected=[]

        candidate_indices=list(
            range(len(self.documents))
        )

        first = np.argmax(
            similarities
        )

        selected.append(first)

        candidate_indices.remove(first)

        while(
            len(selected)<top_k and candidate_indices
        ):
            mmr_scores=[]

            for idx in candidate_indices:
                relevence=similarities[idx]

                diversity=max(
                    np.dot(
                        self.embeddings[idx],
                        self.embeddings[s]
                    ) 
                    for s in selected
                )

                mmr_score =(
                    lambda_param*relevence

                    (1-lambda_param)*diversity
                )

                mmr_scores.append((idx,mmr_score))

            best_idx=max(
                mmr_scores,
                key=lambda x:x[1]
            )[0]

            selected.append(best_idx)

            candidate_indices.remove(
                best_idx
            )

        results=[]

        for idx in selected:
            results.append({
                "content":self.documents[idx],
                "score":float(similarities[idx])
            })
        
        return results
    
    def get_relevant_documents(
            self,
            query,
            search_type="similarity",
            top_k=3
    ):
        if search_type=="mmr":

            return self.mmr_search(
                query=query,
                top_k=top_k
            )
        
        return self.similarity_search(
            query=query,
            top_k=top_k
        )
    
def main():
    documents = [

        "Python is a programming language.",

        "Machine learning uses training data.",

        "Large language models generate text.",

        "Transformers power modern AI systems.",

        "Neural networks learn patterns.",

        "Cricket is popular in India."
    ]

    retriever = Retriever(
        documents
    )

    query=(        "How do transformers work?")

    results = (
        retriever.get_relevant_documents(query=query,
                                         search_type="similarity",
                                         top_k=3
                                         )
    )

    print("\nretrieved documents")
    print("-"*60)

    for doc in results:

        print(
            f"Score: {doc['score']:.4f}"
        )

        print(doc["content"])

        print("-" * 60)


if __name__ == "__main__":
    main()