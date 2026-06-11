# Query
#   ↓
# Retriever (Fast)
#   ↓
# Top 20 Docs
#   ↓
# Reranker (Accurate)
#   ↓
# Top 5 Docs
#   ↓
# LLM

"""
07_reranker.py

Goal:
- Learn reranking
- Improve retrieval quality
- Use CrossEncoder models

Install:
pip install sentence-transformers torch
"""


from sentence_transformers import CrossEncoder

class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.model = CrossEncoder(model_name)

    def rerank(
            self,
            query,
            documents,
            top_k=5
    ):
        pairs=[
            (query,doc) for doc in documents
        ]

        scores = self.model.predict(pairs)

        ranked=[]

        for doc, score in zip(documents,scores):
            ranked.append({
                "document":doc,
                "score":float(score)
            })

        ranked.sort(
            key=lambda x:x["score"],
            reverse=True
        )
        return ranked[:top_k]
    
def main():
    query = (
        "How does self-attention work?"
    )

    retrieved_docs = [

        "Attention helps models focus on important words.",

        "Transformers use self-attention to connect tokens across a sequence.",

        "Neural networks learn patterns from data.",

        "Cricket is popular in India.",

        "Large language models are based on transformers."
    ]

    reranker = Reranker()

    results = reranker.rerank(
        query=query,
        documents=retrieved_docs,
        top_k=3
    )
    print("\nReranked Results")
    print("=" * 60)

    for rank, item in enumerate(
        results,
        start=1
    ):

        print(
            f"Rank {rank}"
        )

        print(
            f"Score: {item['score']:.4f}"
        )

        print(
            item["document"]
        )

        print("-" * 60)


if __name__ == "__main__":
    main()