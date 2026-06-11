# User Question
#       ↓
# Retriever
#       ↓
# Top 10 Chunks
#       ↓
# Reranker
#       ↓
# Top 3 Chunks
#       ↓
# Prompt Builder
#       ↓
# LLM
#       ↓
# Final Answer
"""
08_rag_pipeline.py

Goal:
- Connect retrieval + reranking + prompting + generation
- Build a complete RAG pipeline
- Return grounded answers

Install:
pip install sentence-transformers transformers torch
"""

from sentence_transformers import(
    SentenceTransformer,
    CrossEncoder
)

from transformers import pipeline
import numpy as np

class Retriever:
    def __init__(self,documents):
        self.documents = documents

        self.embedding_model = (
            SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

        self.embeddings = (
            self.embedding_model.encode(
                documents,
                normalize_embeddings=True
            )
        )

    def retrieve(
            self,
            query,
            top_k=10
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

        indices = np.argsort(
            scores
        )[::-1][:top_k]

        return [
            self.documents[i] for i in indices
        ]

class Reranker:
    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def rerank(self,
               query,
               documents,
               top_k=3
               ):
        pairs = [
            (query,doc) for doc in documents
        ]

        scores = self.model.predict(pairs)

        ranked = list(zip(documents,scores))

        ranked.sort(
            key=lambda x:x[1],
            reverse=True
        )

        return [
            doc for doc,_ in ranked[:top_k]
        ]
    

class PromptBuilder:
    @staticmethod
    def build_context(documents):

        context=""

        for i , doc in enumerate(documents,start=1):
            contex+=(
                f"[Document {i}\n]"
                f"{doc}\n\n"
            )
        return context
    
    @staticmethod
    def build_prompt(
        context,question
    ):
        return f"""
        You are a helpful assistant.

        Use ONLY the supplied context.

        If the answer is not found in the
        context, say:

        "I don't know based on the provided context."

        Context:

        {context}

        Question:
        {question}

        Answer:
        """
    

class Generator:
    def __init__(self):
        self.llm=pipeline(
            "text-generation",
            model="google/flan-t5-base"
        )
    
    def generate(
            self,prompt
    ):
        result = self.llm(
            prompt,max_lenght=256
        )
        
        return result[0]["generated_text"]


class RAGPipeline:

    def __init__(self,documents):
        self.retriever = Retriever(documents)

        self.reranker =Reranker()

        self.generator =Generator()

    
    def ask(self,question):

        retrieved_docs=(
            self.retriever.retrieve(
                question,
                top_k=10
            )
        )

        reranked_docs =(
            self.reranker.rerank(
                question,
                retrieved_docs,
                top_k=3
            )
        )

        context = (
            PromptBuilder.build_context(retrieved_docs)
        )

        prompt = (
            PromptBuilder.build_prompt(
                context=context,
                question=question
            )
        )

        answer=(
            self.generator.generate(prompt)
        )

        return {
            "question":question,
            "retrieved_docs":reranked_docs,
            "answer":answer
        }
    
def main():
    documents = [

        "Transformers use self-attention mechanisms.",

        "Large language models are built using transformers.",

        "Attention allows tokens to interact with each other.",

        "Neural networks learn patterns from data.",

        "Vector databases store embeddings.",

        "Cricket is one of the most popular sports in India."
    ]

    rag = RAGPipeline(documents)

    question = (
                "Why are transformers useful?"

    )

    result = rag.ask(question)

    print("\nQUESTION")
    print("=" * 60)
    
    print(result["question"])
    print("\nCONTEXT")
    print("=" * 60)
    
    for doc in result[
        "retrieved_docs"
    ]:
        print(doc)

    print("\nANSWER")
    print("=" * 60)
    print(result["answer"])


if __name__ == "__main__":
    main()