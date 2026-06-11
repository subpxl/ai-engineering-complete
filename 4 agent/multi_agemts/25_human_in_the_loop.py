# # User Goal
# #     │
# #     ▼
# # Planner Agent
# #     │
# #     ▼
# # Proposed Action
# #     │
# #     ▼
# # Human Approval
# #     │
# #  ┌───┴────┐
# #  │        │
# # Approve  Reject
# #  │        │
# #  ▼        ▼
# # Execute  Revise Plan
# #  │
# #  ▼
# # Final Result


# User Goal
#     │
#     ▼
# Planner Agent
#     │
#     ▼
# Proposed Action
#     │
#     ▼
# Human Approval
#     │
#  ┌───┴────┐
#  │        │
# Approve  Reject
#  │        │
#  ▼        ▼
# Execute  Revise Plan
#  │
#  ▼
# Final Result
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"

class PlannerAgent:

    def run(self, goal):

        prompt = f"""
You are a planning agent.

Goal:
{goal}

Create a step-by-step plan.

Format:

STEP 1: ...
STEP 2: ...
STEP 3: ...
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

class WorkerAgent:

    def run(self, task):

        prompt = f"""
You are a worker.

Task:
{task}

Complete the task.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

class HumanInTheLoopAgent:

    def __init__(self):

        self.planner = PlannerAgent()
        self.worker = WorkerAgent()

    def get_steps(self, plan):

        steps = []

        for line in plan.splitlines():

            line = line.strip()

            if line.upper().startswith("STEP"):
                steps.append(line)

        return steps

    def run(self, goal):

        print("\nCreating plan...\n")

        plan = self.planner.run(goal)

        print(plan)

        approval = input(
            "\nApprove this plan? (yes/no): "
        )

        if approval.lower() != "yes":

            print(
                "\nPlan rejected by user."
            )

            return "Execution cancelled."

        print(
            "\nPlan approved."
        )

        results = []

        steps = self.get_steps(plan)

        for step in steps:

            print(
                f"\nExecuting: {step}"
            )

            result = self.worker.run(step)

            results.append(result)

        summary_prompt = f"""
Goal:
{goal}

Execution Results:
{results}

Create a final summary.
"""

        response = client.responses.create(
            model=MODEL,
            input=summary_prompt
        )

        return response.output_text


def main():

    agent = HumanInTheLoopAgent()

    while True:

        goal = input("\nGoal: ")

        if goal.lower() == "exit":
            break

        result = agent.run(goal)

        print("\nFinal Result:\n")
        print(result)


if __name__ == "__main__":
    main()