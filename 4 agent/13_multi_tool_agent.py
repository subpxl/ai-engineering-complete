from collections import abc
from openai import OpenAI
import math

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class CalculatorTool:

    name = "calculator"

    def run(self, expression):
        try:
            result = eval(
                expression,
                {"__builtins__": {}},
                {
                    "sqrt": math.sqrt,
                    "pow": pow,
                    "abs": abs
                }
            )

            return str(result)

        except Exception as e:
            return f"ERROR: {e}"


class SearchTool:

    name = "search"

    def run(self, query):
        return f"Search Result: {query}"


class MultiTolAgent:
    def __init__(self):
        self.tools={
            "calculator":CalculatorTool(),
            "search":SearchTool()
        }

    def create_plan(self,user_input):
        prompt = f"""
        you area agent planner.

        avialble tools:
        calculator
        search 

        forthe user erquest , create a plan

        return format:
        tool: tool_name
        input: tool_input

        one action per block

        user request:
        {user_input}
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def execute_plan(self,plan):

        lines = [
            line.strip()
            for line in plan.splitlines()
            if line.strip()
        ]

        results =[]

        current_tool=None

        for line in lines:
            if line.startswith("tool:"):
                current_tool =(
                    line.replace("tool:","")
                    .strip().lower()
                )

            elif line.startswith("input:"):
                tool_input=(
                    line.replace("input:","")
                    .strip()
                )
                if current_tool in self.tools:
                    output = self.tools[
                        current_tool
                    ].run(tool_input)

                    results.append(
                        {
                            "tool": current_tool,
                            "input": tool_input,
                            "output": output,
                        }                 
                    )
        return results

    

    def generate_final_answer(
        self,
        user_input,
        tool_results,   
    ):
            context = ""
            for result in tool_results:
                context +=f"""
                Tool : {result['tool']}
                Input : {result['input']}
                Output : {result['output']}
                """
            
            prompt =f"""
            user request:
            {user_input}

            tool results:
            {context}

            generate the final response.
            """
            response=client.responses.create(
                model=MODEL,
                input=prompt
            )

            return response.output_text

    def run(self, user_input):

        print("\nCreating Plan...\n")

        plan = self.create_plan(user_input)

        print(plan)

        print("\nExecuting Tools...\n")

        results = self.execute_plan(plan)

        for result in results:
            print(result)

        print("\nGenerating Final Answer...\n")

        answer = self.generate_final_answer(
            user_input,
            results
        )

        return answer

def main():
    agent = MultiTolAgent()

    while True:
        user_input=input("\n User : ")

        if user_input.lower()=="exit":
            break

        agent_response = agent.run(user_input)
        print("\n AI Agent : ")
        print(agent_response)

if __name__ == "__main__":
    main()