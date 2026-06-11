from openai import OpenAI
from docx import Document
from pypdf import PdfReader
import os

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class DocumentProcessingAgent:

    def load_document(self, filepath):

        extension = os.path.splitext(filepath)[1].lower()

        if extension == ".txt":
            return self.read_txt(filepath)

        elif extension == ".pdf":
            return self.read_pdf(filepath)

        elif extension == ".docx":
            return self.read_docx(filepath)

        else:
            raise ValueError(
                f"Unsupported file type: {extension}"
            )

    def read_txt(self, filepath):

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as f:
            return f.read()

    def read_pdf(self, filepath):

        reader = PdfReader(filepath)

        text = ""

        for page in reader.pages:
            text += page.extract_text() + "\n"

        return text

    def read_docx(self, filepath):

        doc = Document(filepath)

        text = []

        for para in doc.paragraphs:
            text.append(para.text)

        return "\n".join(text)

    def summarize_document(self, text):

        prompt = f"""
You are a document analyst.

Summarize the following document.

Document:
{text[:10000]}
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def extract_key_points(self, text):

        prompt = f"""
Extract the most important points.

Document:
{text[:10000]}
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def answer_question(
        self,
        text,
        question
    ):

        prompt = f"""
Document:
{text[:10000]}

Question:
{question}

Answer using only information
from the document.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def run(self, filepath):

        print("\nLoading document...\n")

        text = self.load_document(filepath)

        print("Characters loaded:",
              len(text))

        print("\nCreating summary...\n")

        summary = self.summarize_document(text)

        print(summary)

        print("\nKey Points...\n")

        key_points = self.extract_key_points(text)

        print(key_points)

        while True:

            question = input(
                "\nAsk a question (exit to quit): "
            )

            if question.lower() == "exit":
                break

            answer = self.answer_question(
                text,
                question
            )

            print("\nAnswer:")
            print(answer)


def main():

    agent = DocumentProcessingAgent()

    filepath = input(
        "Enter document path: "
    )

    agent.run(filepath)


if __name__ == "__main__":
    main()