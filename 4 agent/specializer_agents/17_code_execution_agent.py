from openai import OpenAI
import subprocess
import tempfile
import os

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class CodeExecutionAgent:
    def generate_code(self, task):
        prompt = f"""
You are a Python coding assistant.

Write only Python code.

Task:
{task}
"""    
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def extract_code(self, text):

        if "```python" in text:
            return text.split("```python")[1].split("```")[0]

        if "```" in text:
            return text.split("```")[1].split("```")[0]

        return text

    def execute_code(self, code):

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False
        ) as f:

            f.write(code)
            filename = f.name

        try:
            result = subprocess.run(
                ["python", filename],
                capture_output=True,
                text=True,
                timeout=20
            )

            output = result.stdout
            error = result.stderr

            return output if output else error

        finally:
            os.remove(filename)

    def run(self, task):

        print("\nGenerating code...\n")

        raw_response = self.generate_code(task)

        code = self.extract_code(raw_response)

        print("Generated Code:\n")
        print(code)

        print("\nExecuting...\n")

        result = self.execute_code(code)

        return result

def main():

    agent = CodeExecutionAgent()

    while True:

        user_input = input("\nTask: ")

        if user_input.lower() == "exit":
            break

        result = agent.run(user_input)

        print("\nResult:")
        print(result)


if __name__ == "__main__":
    main()