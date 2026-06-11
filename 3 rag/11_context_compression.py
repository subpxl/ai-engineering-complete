"""
11_context_compression.py

Goal:
- Compress retrieved context
- Reduce token usage
- Keep only relevant information

Install:
pip install sentence-transformers numpy
"""

import re
import numpy as np

from sentence_transformers import(    SentenceTransformer
)

class ContextCompressor:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(
            model_name
        )

    def split_sentences(self,text):
        sentences=re.split(
            r"(?<=[.!?])\s+",
            text   
        )

        return [
            s.strip()
            for s in sentences if s.strip()
        ]
    

    def compress(
            self,
            query,
            documents,
            top_sentences=5
    ):
        all_sentences=[]

        for doc in documents:

            sentences = (
                self.split_sentences(doc)
            )

            all_sentences.extend(sentences)

        query_embedding=(
            self.model.encode(
                query,
                normalize_embeddings=True
            )
        )
        
        sentence_embeddings=(
            self.model.encode(
                all_sentences,
                normalize_embeddings=True
            )
        )

        scores = np.dot(
            sentence_embeddings,
            query_embedding
        )

        ranked_indices=(
            np.argsort(scores)[::-1]
        )

        compressed_context=[]

        for idx in ranked_indices[:top_sentences]:
            compressed_context.append({
                            "sentence":
                    all_sentences[idx],

                "score":
                    float(scores[idx])   
            })

        return compressed_context
    


def main():

    retrieved_docs = [

        """
        Transformers are neural networks.
        They use self-attention mechanisms.
        Self-attention allows tokens to
        interact with one another.
        Transformers power modern LLMs.
        """,

        """
        Large language models are trained
        on massive datasets.
        Most modern models use transformer
        architectures.
        Fine tuning improves performance.
        """
    ]

    query = (
        "How does self-attention work?"
    )

    compressor = (
        ContextCompressor()
    )

    compressed = (
        compressor.compress(
            query=query,
            documents=retrieved_docs,
            top_sentences=4
        )
    )

    print("\nCOMPRESSED CONTEXT")
    print("=" * 60)

    for item in compressed:

        print(
            f"Score: "
            f"{item['score']:.4f}"
        )

        print(
            item["sentence"]
        )

        print("-" * 60)


if __name__ == "__main__":
    main()