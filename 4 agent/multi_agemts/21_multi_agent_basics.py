from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class ResearchAgent:

    def run(self, task):

        prompt = f"""
You are a research agent.

Task:
{task}

Provide factual information.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class AnalystAgent:

    def run(self, task):

        prompt = f"""
You are an analyst.

Task:
{task}

Analyze the information carefully.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class WriterAgent:

    def run(self, task):

        prompt = f"""
You are a writer.

Task:
{task}

Write a clear final response.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class ManagerAgent:

    def __init__(self):

        self.researcher = ResearchAgent()
        self.analyst = AnalystAgent()
        self.writer = WriterAgent()

    def run(self, user_request):

        print("\nResearch Agent Working...\n")

        research = self.researcher.run(
            user_request
        )

        print(research)

        print("\nAnalyst Agent Working...\n")

        analysis = self.analyst.run(
            f"""
Research Findings:

{research}

Analyze and summarize.
"""
        )

        print(analysis)

        print("\nWriter Agent Working...\n")

        final_answer = self.writer.run(
            f"""
User Request:
{user_request}

Research:
{research}

Analysis:
{analysis}

Write the final answer.
"""
        )

        return final_answer


def main():

    manager = ManagerAgent()

    while True:

        user_input = input(
            "\nUser: "
        )

        if user_input.lower() == "exit":
            break

        answer = manager.run(
            user_input
        )

        print("\nFinal Answer:\n")
        print(answer)


if __name__ == "__main__":
    main()