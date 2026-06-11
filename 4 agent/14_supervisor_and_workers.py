from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"

class ResearchWorker:
    name="research"

    def run(self,task):
        prompt=f"""
       you are a research worker.

       task:
       {task}

       provide factual information. 
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

class WriterWorker:
    name="writer"

    def run(self,task):
        prompt=f"""
        you are a writer.
        
        task:
        {task}

        write a clear response.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class SupervisorAgent:
    def __init__(self):
        self.workers={
            "research":ResearchWorker(),
            "writer":WriterWorker()
        }

    def create_plan(self,user_input):
        prompt=f"""
        you are a supervisor agent.

        available workers:
        - research
        - writer
        
        break the user request into tasks.

        returm format:

        worker: worker_name
        task: task_description

        user request:
        {user_input}
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text

    def execute_plan(self,plan):
        lines=[
            line.strip() for line in plan.splitlines() if line.strip()
        ]

        results = []

        current_worker = None

        for line in lines:
            if line.lower().startswith("worker:"):
                current_worker=(
                    line.replace("worker:","").strip().lower()
                )

            elif line.lower().startswith("task:"):
                task=(
                    line.replace("task:","").strip()
                )

                if current_worker in self.workers:
                    output=self.workers[
                         current_worker
                    ].run(task)

                    results.append({
                        "worker":current_worker,
                        "task":task,
                        "output":output
                    })
        return results

    def generate_final_answer(
        self,
        user_input,
        worker_results
    ):
        context=""

        for result in worker_results:
            context +=f"""
            Worker: {result['worker']}
            Task: {result['task']}
            Output: {result['output']}
            """
        
        prompt =f"""
        user request:
        {user_input}

        worker results:
        {context}

        create the final answer
        """
        
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def run(self,user_input):
        print("\ncreating plan ..\n")

        plan = self.create_plan(user_input)
        print(plan)

        results = self.execute_plan(plan)

        for result in results:
            print(result)

        print("\ngenerating final answer...\n")

        answer = self.generate_final_answer(
            user_input,
            results
        )

        return answer

def main():
    agent = SupervisorAgent()

    while True:
        user_input = input("\nuser: ")

        if user_input.lower()=="exit":
            break
        answer = agent.run(user_input)

        print("\n ai supervisor")
        print(answer)

if __name__ == "__main__":
    main()