# User
#   │
#   ▼
# Supervisor Agent
#   │
#   ├── Research Agent
#   ├── Analyst Agent
#   └── Writer Agent
#   │
#   ▼
# Final Answer

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class BaseAgent:

    def __init__(self, role):
        self.role = role

    def run(self, task):

        prompt = f"""
You are a {self.role}.

Task:
{task}

Provide your best response.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class SupervisorAgent:

    def __init__(self):

        self.researcher = BaseAgent("Research Specialist")
        self.analyst = BaseAgent("Business Analyst")
        self.writer = BaseAgent("Professional Writer")
    
    def create_plan(self,user_request):
        prompt =f"""
        You are a supervisor.

Available agents:
1. Research Agent
2. Analyst Agent
3. Writer Agent 


User Request:
{user_request}

create task for each agent.

format:
research:
...

analysis:
...

writing:
...
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


    def extract_section(self,plan,section_name):
        lines = plan.splitlines()
        collecting = False
        content = []
        for line in lines:

            if line.startswith(section_name):
                collecting = True
                continue

            if (
                collecting and
                line.strip().endswith(":")
            ):
                break

            if collecting:
                content.append(line)

        return "\n".join(content).strip()

    
    def run(self,user_request):
        print("\nCreating plan...\n")
        plan = self.create_plan(
            user_request
        )
        print(plan)
        research_task = self.extract_section(
            plan,
            "RESEARCH:"
        )

        analysis_task = self.extract_section(
            plan,
            "ANALYSIS:"
        )

        writing_task = self.extract_section(
            plan,
            "WRITING:"
        )

        print("\nResearch Agent...\n")
        research_result = (
            self.researcher.run(
                research_task
            )
        )

        print("\nAnalysis Agent...\n")

        analysis_result = (
            self.analyst.run(
                f"""
Task:
{analysis_task}

Research:
{research_result}
"""
            )
        )

        print("\nWriter Agent...\n")

        final_answer = self.writer.run(
            f"""
User Request:
{user_request}

Writing Task:
{writing_task}

Research Findings:
{research_result}

Analysis Findings:
{analysis_result}

Create the final response.
"""
        )

        return final_answer

def main():

    supervisor = SupervisorAgent()

    while True:

        user_input = input("\nUser: ")

        if user_input.lower() == "exit":
            break

        answer = supervisor.run(
            user_input
        )

        print("\nFinal Answer:\n")
        print(answer)


if __name__ == "__main__":
    main()