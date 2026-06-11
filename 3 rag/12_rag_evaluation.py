"""
12_rag_evaluation.py

Goal:
- Evaluate retrieval quality
- Evaluate answer quality
- Measure RAG performance

Install:
pip install sentence-transformers numpy
"""

import numpy as np

from sentence_transformers import (
    SentenceTransformer
)


class RAGEvaluator:

    def __init__(self):

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def similarity(
        self,
        text1,
        text2
    ):

        embeddings = self.model.encode(
            [text1, text2],
            normalize_embeddings=True
        )

        return float(
            np.dot(
                embeddings[0],
                embeddings[1]
            )
        )

    def context_precision(
        self,
        retrieved_docs,
        relevant_docs
    ):

        retrieved_set = set(
            retrieved_docs
        )

        relevant_set = set(
            relevant_docs
        )

        if len(retrieved_set) == 0:

            return 0.0

        relevant_retrieved = len(
            retrieved_set &
            relevant_set
        )

        return (
            relevant_retrieved
            /
            len(retrieved_set)
        )

    def context_recall(
        self,
        retrieved_docs,
        relevant_docs
    ):

        relevant_set = set(
            relevant_docs
        )

        if len(relevant_set) == 0:

            return 0.0

        retrieved_set = set(
            retrieved_docs
        )

        relevant_retrieved = len(
            retrieved_set &
            relevant_set
        )

        return (
            relevant_retrieved
            /
            len(relevant_set)
        )

    def answer_relevancy(
        self,
        question,
        answer
    ):

        return self.similarity(
            question,
            answer
        )

    def faithfulness(
        self,
        answer,
        context
    ):

        return self.similarity(
            answer,
            context
        )

    def evaluate(
        self,
        question,
        answer,
        context,
        retrieved_docs,
        relevant_docs
    ):

        results = {

            "context_precision":

                self.context_precision(
                    retrieved_docs,
                    relevant_docs
                ),

            "context_recall":

                self.context_recall(
                    retrieved_docs,
                    relevant_docs
                ),

            "answer_relevancy":

                self.answer_relevancy(
                    question,
                    answer
                ),

            "faithfulness":

                self.faithfulness(
                    answer,
                    context
                )
        }

        return results


def main():

    question = (
        "How do transformers work?"
    )

    retrieved_docs = [

        "Transformers use self-attention.",

        "Large language models use transformers.",

        "Cricket is popular in India."
    ]

    relevant_docs = [

        "Transformers use self-attention.",

        "Large language models use transformers."
    ]

    context = "\n".join(
        retrieved_docs
    )

    answer = (
        "Transformers work using self-attention "
        "mechanisms that allow tokens to "
        "interact with each other."
    )

    evaluator = (
        RAGEvaluator()
    )

    scores = (
        evaluator.evaluate(
            question=question,
            answer=answer,
            context=context,
            retrieved_docs=retrieved_docs,
            relevant_docs=relevant_docs
        )
    )

    print("\nRAG EVALUATION")
    print("=" * 60)

    for metric, score in (
        scores.items()
    ):

        print(
            f"{metric}: "
            f"{score:.4f}"
        )


if __name__ == "__main__":
    main()