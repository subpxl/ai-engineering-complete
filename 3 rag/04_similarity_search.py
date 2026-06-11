"""
04_similarity_search.py

Goal:
- Learn similarity search
- Compute cosine similarity
- Apply top-k retrieval
- Apply score threshold
- Filter by metadata
"""


from sentence_transformers import SentenceTransformer
import numpy as np

class SimilaritySearch:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

        self.documents = []

        self.embeddings = None

    def add_documents(self,documents):

        self.documents = documents

        texts = [
            doc["content"] for doc in documents
        ]

        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True
        )

    def search(
            self,
            query,
            top_k=3,
            threshold=0.3,
            category=None
    ):
        query_embedding= self.model.encode(
            query,
            normalize_embeddings=True
        )

        similarities = np.dot(
            self.embeddings,
            query_embedding
        )

        results = []

        for idx, score in enumerate(similarities):

            document = self.documents[idx]

            if score<threshold:
                continue
        
            if category:

                if (document["category"] !=category):
                    continue
            
            results.append({
                "content":
                document["content"],
                "category":document["category"],
                "score":float(score)
            })
        
        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )
        return results[:top_k]
    
def main():

    documents = [

        {
            "content":
            "Python is a programming language.",
            "category":
            "programming"
        },

        {
            "content":
            "Machine learning uses training data.",
            "category":
            "ai"
        },

        {
            "content":
            "Large language models generate text.",
            "category":
            "ai"
        },

        {
            "content":
            "Cricket is popular in India.",
            "category":
            "sports"
        },

        {
            "content":
            "Football is played worldwide.",
            "category":
            "sports"
        }
    ]

    search_engine = SimilaritySearch()
    search_engine.add_documents(
        documents
    )

    query=(
        "how do language models work?"
    )

    results = search_engine.search(
        query=query,
        top_k=3,
        threshold=0.25
    )

    print("\nQuery")
    print(query)

    print("\nResults")
    print("-"*60)

    for result in results:
        print(
            f"score: {result['score']:.4f}"
        )

        print(
            f"category: {result['category']}"
        )

        print(f"content: {result['content']}")

        print("-"*60)

if __name__=="__main__":
    main()