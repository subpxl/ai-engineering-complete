from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class PlanningAgent:
    def create_plan(self,task):
        prompt = f"""
        create a short step by step plan for the following task

        task:
        {task}
        return one step per line
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        plan_text =response.output_text.strip()

        steps = [
            step.strip("-•123456789.")
            for  step in plan_text.splitlines() if step.strip()
        ]
        return steps

    def execute_step(self,step):
        print(f"\nexecutig: {step}")

        prompt=f"""
        perform the following step and give the result.

        step:
        {step}
        """
        
        response= client.responses.create(
            model=MODEL,
            input=prompt,
        )

        return response.output_text

    def solve(self,task):
        print("\n generating plan... \n")
        steps = self.create_plan(task)

        print ("Plan:")
        for i ,step in enumerate(steps,start=1):
            print(f"{i}. {step}")

        results=[]

        for i, step in enumerate(steps,start=1):
            result = self.execute_step(step)

            results.append(
                f"step{i}: {step}\n Result:\n{result}"
            )
            summary_prompt=f"""
            task:
            {task}

            execution results:
            {chr(10).join(results)}
            
            provide the final answer> 
            """

            final_response = client.responses.create(
                model=MODEL,
                input=summary_prompt,
            )

            return final_response.output_text


def main():
    agent = PlanningAgent()

    while True:
        task = input("\ngoal (or exit): ")

        if task.lower()=="exit":
            break

        answer = agent.solve(task)
        print("\n final answer:")
        print(answer)

if __name__ == "__main__":
    main()