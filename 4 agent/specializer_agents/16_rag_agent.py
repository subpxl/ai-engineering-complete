from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class Retriever:
    def retrieve(self, question):

        documents = [
            "Python is a programming language.",
            "Machine learning is a subset of AI.",
            "RAG combines retrieval and generation."
        ]

        return "\n".join(documents)


class RAGAgent:

    def __init__(self):
        self.retriever = Retriever()

    def run(self, question):

        context = self.retriever.retrieve(
            question
        )
        prompt = f"""
        Context:
        {context}

        Question:
        {question}

        Answer only from the context.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

agent = RAGAgent()

print(
    agent.run(
        "What is machine learning?"
    )
)