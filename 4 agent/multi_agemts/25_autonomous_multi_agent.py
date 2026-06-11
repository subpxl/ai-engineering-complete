# User Goal
#     │
#     ▼
# Supervisor Agent
#     │
#     ▼
# Create Plan
#     │
#     ▼
# Execute Task
#     │
#     ▼
# Review Result
#     │
#     ▼
# Goal Complete?
#  ┌──Yes──► Final Answer
#  │
#  No
#  │
#  ▼
# Create Next Task
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"



class WorkerAgent:
    def run(self,task):
        prompt=f"""
        you are a worker agent

        task:
        {task}

        complete the task and return the result.

        """
        response =client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text


class ReviewerAgent:
    def run(self,goal,history):
        prompt=f"""
        goal :
        {goal}

        work completed:
        {history}

        determine wether the goal has been achieved.

        respond with:

        Status :complete 
        or 
        status continue

        if continue:
            provide NEXT_TASK
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text



class AutonomousSupervisor:
    def __init__(self):
        self.worker = WorkerAgent()
        self.reviewer = ReviewerAgent()

    def run(self,goal,max_iterations=5):
        history = []
        current_task = goal

        for step in range(max_iterations):
            print(f"\n step {step+1}")

            worker_output = (
                self.worker.run(
                    current_task
                )
            )

            history.append(
                {
                    "task":current_task,
                    "result":worker_output
                }
            )

            review = (
                self.reviewer.run(
                    goal,history
                )
            )
            print("\nreview")
            print(review)

            if (
                "status: complete" in review.lower()
            ):
                print("\n=== goal achieved ===")
                break

            next_task = (
                line.replace("next_task:","")
                for line in review.splitlines()
                if "next_task:" in line.lower()
            )
            if not next_task:
                break

            current_task=next_task
        
        return self.geneate_report(
            goal,
            history
        )
    
    def geneate_report(
        self,
        goal,
        history
    ):
        prompt=f"""
        Goal:
        {goal}

        execution history:
        {history}

        create the final report.
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text


def main():
    supervisor = (AutonomousSupervisor())

    while True:
        goal = input("\ngoal: ")
        if goal.lower()=="exit":
            break

        result = supervisor.run(goal)
        print(
            "\nFinal Report:\n"
        )

        print(result)


if __name__ == "__main__":
    main()