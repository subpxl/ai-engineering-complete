"""
13_mini_rag_project.py

Mini End-to-End RAG Project

Features:
- Document ingestion
- Chunking
- Embeddings
- Vector search
- Reranking
- Context compression
- Prompting
- Generation

Install:

pip install \
sentence-transformers \
transformers \
rank-bm25 \
numpy \
torch
"""

import re
import numpy as np

from rank_bm25 import BM25Okapi

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from transformers import pipeline


# =====================================
# DOCUMENT LOADER
# =====================================

class DocumentLoader:

    @staticmethod
    def load(path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            return f.read()


# =====================================
# CHUNKER
# =====================================

class Chunker:

    @staticmethod
    def chunk(
        text,
        chunk_size=400
    ):

        chunks = []

        for i in range(
            0,
            len(text),
            chunk_size
        ):

            chunks.append(
                text[i:i+chunk_size]
            )

        return chunks


# =====================================
# HYBRID RETRIEVER
# =====================================

class HybridRetriever:

    def __init__(
        self,
        chunks
    ):

        self.chunks = chunks

        self.embedding_model = (
            SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

        self.embeddings = (
            self.embedding_model.encode(
                chunks,
                normalize_embeddings=True
            )
        )

        tokenized = [

            c.lower().split()

            for c in chunks
        ]

        self.bm25 = BM25Okapi(
            tokenized
        )

    def retrieve(
        self,
        query,
        top_k=10
    ):

        query_embedding = (
            self.embedding_model.encode(
                query,
                normalize_embeddings=True
            )
        )

        vector_scores = np.dot(
            self.embeddings,
            query_embedding
        )

        bm25_scores = (
            self.bm25.get_scores(
                query.lower().split()
            )
        )

        vector_scores = (
            vector_scores
            /
            (
                vector_scores.max()
                + 1e-8
            )
        )

        bm25_scores = (
            bm25_scores
            /
            (
                bm25_scores.max()
                + 1e-8
            )
        )

        hybrid_scores = (
            0.6 * vector_scores
            +
            0.4 * bm25_scores
        )

        indices = np.argsort(
            hybrid_scores
        )[::-1][:top_k]

        return [
            self.chunks[i]
            for i in indices
        ]


# =====================================
# RERANKER
# =====================================

class Reranker:

    def __init__(self):

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def rerank(
        self,
        query,
        docs,
        top_k=5
    ):

        pairs = [

            (query, doc)

            for doc in docs
        ]

        scores = (
            self.model.predict(
                pairs
            )
        )

        ranked = list(
            zip(docs, scores)
        )

        ranked.sort(
            key=lambda x: x[1],
            reverse=True
        )

        return [

            doc

            for doc, _

            in ranked[:top_k]
        ]


# =====================================
# CONTEXT COMPRESSOR
# =====================================

class ContextCompressor:

    def __init__(self):

        self.model = (
            SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

    def compress(
        self,
        query,
        docs,
        top_sentences=6
    ):

        sentences = []

        for doc in docs:

            pieces = re.split(
                r"(?<=[.!?])\s+",
                doc
            )

            sentences.extend(
                pieces
            )

        query_embedding = (
            self.model.encode(
                query,
                normalize_embeddings=True
            )
        )

        sentence_embeddings = (
            self.model.encode(
                sentences,
                normalize_embeddings=True
            )
        )

        scores = np.dot(
            sentence_embeddings,
            query_embedding
        )

        indices = np.argsort(
            scores
        )[::-1][:top_sentences]

        return "\n".join(
            sentences[i]
            for i in indices
        )


# =====================================
# PROMPT BUILDER
# =====================================

class PromptBuilder:

    @staticmethod
    def build(
        question,
        context
    ):

        return f"""
You are a helpful assistant.

Use only the supplied context.

If the answer is not present,
say:

I don't know based on the provided context.

Context:

{context}

Question:

{question}

Answer:
"""


# =====================================
# GENERATOR
# =====================================

class Generator:

    def __init__(self):

        self.llm = pipeline(
            "text2text-generation",
            model="google/flan-t5-base"
        )

    def generate(
        self,
        prompt
    ):

        result = self.llm(
            prompt,
            max_length=256
        )

        return result[0][
            "generated_text"
        ]


# =====================================
# RAG SYSTEM
# =====================================

class MiniRAG:

    def __init__(
        self,
        document_path
    ):

        text = (
            DocumentLoader.load(
                document_path
            )
        )

        chunks = (
            Chunker.chunk(
                text
            )
        )

        self.retriever = (
            HybridRetriever(
                chunks
            )
        )

        self.reranker = (
            Reranker()
        )

        self.compressor = (
            ContextCompressor()
        )

        self.generator = (
            Generator()
        )

    def ask(
        self,
        question
    ):

        docs = (
            self.retriever.retrieve(
                question
            )
        )

        docs = (
            self.reranker.rerank(
                question,
                docs
            )
        )

        context = (
            self.compressor.compress(
                question,
                docs
            )
        )

        prompt = (
            PromptBuilder.build(
                question,
                context
            )
        )

        answer = (
            self.generator.generate(
                prompt
            )
        )

        return answer


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    rag = MiniRAG(
        "alice.txt"
    )

    question = (
        "tell the story in brief"
    )

    answer = rag.ask(
        question
    )

    print("\nQUESTION")
    print("=" * 60)
    print(question)

    print("\nANSWER")
    print("=" * 60)
    print(answer)