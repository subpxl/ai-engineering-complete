# User Request
#       │
#       ▼
#  Manager Agent
#       │
#  ┌────┼────┐
#  ▼    ▼    ▼
# Research
# Analysis
# Fact Check
# (parallel)
#  └────┼────┘
#       ▼
#  Writer Agent
#       ▼
#  Final Answer
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class ResearchAgent:

    def run(self, task):

        prompt = f"""
You are a research specialist.

Task:
{task}

Provide factual information.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class AnalysisAgent:

    def run(self, task):

        prompt = f"""
You are an analyst.

Task:
{task}

Analyze important ideas and implications.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class FactCheckAgent:

    def run(self, task):

        prompt = f"""
You are a fact-checking specialist.

Task:
{task}

Identify inaccuracies and important facts.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class WriterAgent:

    def run(self, task):

        prompt = f"""
You are a professional writer.

Task:
{task}

Create a clear final response.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class ParallelManager:

    def __init__(self):

        self.researcher = ResearchAgent()
        self.analyst = AnalysisAgent()
        self.fact_checker = FactCheckAgent()
        self.writer = WriterAgent()

    def run_parallel_agents(self, user_request):

        with ThreadPoolExecutor(max_workers=3) as executor:

            research_future = executor.submit(
                self.researcher.run,
                user_request
            )

            analysis_future = executor.submit(
                self.analyst.run,
                user_request
            )

            fact_future = executor.submit(
                self.fact_checker.run,
                user_request
            )

            research = research_future.result()
            analysis = analysis_future.result()
            fact_check = fact_future.result()

        return {
            "research": research,
            "analysis": analysis,
            "fact_check": fact_check
        }

    def run(self, user_request):

        print("\nRunning agents in parallel...\n")

        results = self.run_parallel_agents(
            user_request
        )

        final_prompt = f"""
User Request:
{user_request}

Research Results:
{results['research']}

Analysis Results:
{results['analysis']}

Fact Check Results:
{results['fact_check']}

Create a final answer.
"""

        return self.writer.run(final_prompt)


def main():

    manager = ParallelManager()

    while True:

        user_input = input("\nUser: ")

        if user_input.lower() == "exit":
            break

        answer = manager.run(user_input)

        print("\nFinal Answer:\n")
        print(answer)


if __name__ == "__main__":
    main()