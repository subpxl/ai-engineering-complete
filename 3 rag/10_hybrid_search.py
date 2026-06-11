"""
10_hybrid_search.py

Goal:
- Combine vector search and BM25
- Learn hybrid retrieval
- Improve recall

Install:
pip install sentence-transformers rank-bm25 numpy
"""


import numpy as np

from rank_bm25 import BM25Okapi


from sentence_transformers import(SentenceTransformer)

class HybridSearch:

    def __init__(
            self,
            documents,
            embedding_weight=0.6,
            keyword_weight=0.4
                 ):
        self.documents=documents

        self.embedding_weight=(
            embedding_weight
        )
        
        self.keyword_weight=(
            keyword_weight
        )

        self.embedding_model=(
            SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

        self.embeddings=(
            self.embedding_model.encode(
                documents,
                normalize_embeddings=True
            )
        )

        tokenized_docs=[
            doc.lower().split() for doc in documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_docs
        )

    def vector_search(
            self,
            query
    ):
        query_embedding=(
            self.embedding_model.encode(
                query,
                normalize_embeddings=True
            )
        )

        scores=np.dot(
            self.embeddings,
            query_embedding
        )

        return scores
    
    def keyword_search(
            self,
            query
    ):
        tokens= (
            query.lower().split()
        )

        scores = (
            self.bm25.get_scores(tokens)
        )
        return scores
    
    def search(
            self,
            query,
            top_k=5
    ):
        vector_scores=(
            self.vector_search(query)
        )

        keyword_scores=(
            self.keyword_search(query)
        )

        vector_scoree=(
            vector_scores/(vector_scores.max()+1e-8)
        )

        keyword_scores = (
            keyword_scores/(
                keyword_scores.max()+1e-8
            )
        )

        hybrid_scores=(
            self.embedding_weight*vector_scores
            +
            self.keyword_weight*keyword_scores
        )

        ranked_indices=(
            np.argsort(
                hybrid_scores
            )[::-1]
        )

        results = []

        for idx in ranked_indices[:top_k]:

            results.append({

                "document":
                    self.documents[idx],

                "score":
                    float(
                        hybrid_scores[idx]
                    ),

                "vector_score":
                    float(
                        vector_scores[idx]
                    ),

                "keyword_score":
                    float(
                        keyword_scores[idx]
                    )
            })

        return results
    

def main():
    documents = [

        "Transformers use self attention mechanisms.",

        "Large language models are based on transformers.",

        "The error code ERR_CONNECTION_RESET indicates a network issue.",

        "Vector databases store embeddings.",

        "BM25 is a keyword retrieval algorithm.",

        "Cricket is popular in India."
    ]

    hybrid = HybridSearch(
        documents
    )

    query = (
        "ERR_CONNECTION_RESET"
    )

    results = hybrid.search(
        query=query,
        top_k=3
    )

    print("\nQuery")
    print("=" * 60)

    print(query)

    print("\nResults")
    print("=" * 60)

    for item in results:

        print(
            f"Hybrid Score: "
            f"{item['score']:.4f}"
        )

        print(
            f"Vector Score: "
            f"{item['vector_score']:.4f}"
        )

        print(
            f"Keyword Score: "
            f"{item['keyword_score']:.4f}"
        )

        print(
            item["document"]
        )

        print("-" * 60)


if __name__ == "__main__":
    main()