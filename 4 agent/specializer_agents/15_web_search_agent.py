from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"



class SearchTool:

    def search(self, query):
        return f"Search results for: {query}"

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
            for line in plan.striplines() 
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
    main()  qrt(225) and why is it useful?

Creating Plan...

tool: calculator
input: sqrt(225)

Executing Tools...

Traceback (most recent call last):
  File "C:\Users\shubh\OneDrive\Desktop\POST THIS FIRST THEn anything else\python ai total\4 agent\13_multi_tool_agent.py", line 184, in <module>
    main()
    ~~~~^^
  File "C:\Users\shubh\OneDrive\Desktop\POST THIS FIRST THEn anything else\python ai total\4 agent\13_multi_tool_agent.py", line 179, in main
    agent_response = agent.run(user_input)
  File "C:\Users\shubh\OneDrive\Desktop\POST THIS FIRST THEn anything else\python ai total\4 agent\13_multi_tool_agent.py", line 156, in run    
    results = self.execute_plan(plan)
  File "C:\Users\shubh\OneDrive\Desktop\POST THIS FIRST THEn anything else\python ai total\4 agent\13_multi_tool_agent.py", line 81, in execute_plan
    for line in plan.striplines()
                ^^^^^^^^^^^^^^^
AttributeError: 'str' object has no attribute 'striplines'. Did you mean: 'splitlines'?
(base) PS C:\Users\shubh\OneDrive\D

The error is unrelated to sqrt(225). Your planner correctly generated:

tool: calculator
input: sqrt(225)

The failure occurs here:

for line in plan.striplines()

A Python string has no method named striplines().

Replace it with:

for line in plan.splitlines()

or:

lines = [
    line.strip()
    for line in plan.splitlines()
    if line.strip()
]

So your execute_plan() should begin as:

def execute_plan(self, plan):

    lines = [
        line.strip()
        for line in plan.splitlines()
        if line.strip()
    ]

    results = []

    current_tool = None

What happens after fixing it:

Planner returns:
tool: calculator
input: sqrt(225)
execute_plan() parses it.
It calls:
CalculatorTool().run("sqrt(225)")
Calculator executes:
math.sqrt(225)
Result:
15.0
Tool output becomes:
{
    "tool": "calculator",
    "input": "sqrt(225)",
    "output": "15.0"
}

There is another improvement you should make. Your planner may sometimes return:

Tool: calculator
Input: sqrt(225)

with different capitalization. To make parsing more robust:

if line.lower().startswith("tool:"):

and

elif line.lower().startswith("input:"):

You may also want to print the raw plan before execution for debugging:

print("PLAN:")
print(repr(plan))

The immediate cause of the crash is simply:

plan.striplines()

→ should be

plan.splitlines()
14_supervisor_and_workers.py can you give code forthis 

If you are following the progression from a multi-tool agent, a common "Supervisor and Workers" pattern is:

Supervisor receives the user request.
Supervisor decides which worker should handle each task.
Workers perform specialized jobs.
Supervisor combines the results into a final answer.

Here is a complete example that works with Ollama and the OpenAI-compatible API.

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class ResearchWorker:
    name = "research"

    def run(self, task):
        prompt = f"""
        You are a research worker.

        Task:
        {task}

        Provide factual information.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class WriterWorker:
    name = "writer"

    def run(self, task):
        prompt = f"""
        You are a writer.

        Task:
        {task}

        Write a clear response.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


class SupervisorAgent:

    def __init__(self):
        self.workers = {
            "research": ResearchWorker(),
            "writer": WriterWorker()
        }

    def create_plan(self, user_input):

        prompt = f"""
        You are a supervisor agent.

        Available workers:
        - research
        - writer

        Break the user request into tasks.

        Return format:

        worker: worker_name
        task: task_description

        User Request:
        {user_input}
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def execute_plan(self, plan):

        lines = [
            line.strip()
            for line in plan.splitlines()
            if line.strip()
        ]

        results = []

        current_worker = None

        for line in lines:

            if line.lower().startswith("worker:"):
                current_worker = (
                    line.replace("worker:", "")
                    .strip()
                    .lower()
                )

            elif line.lower().startswith("task:"):

                task = (
                    line.replace("task:", "")
                    .strip()
                )

                if current_worker in self.workers:

                    output = self.workers[
                        current_worker
                    ].run(task)

                    results.append({
                        "worker": current_worker,
                        "task": task,
                        "output": output
                    })

        return results

    def generate_final_answer(
        self,
        user_input,
        worker_results
    ):

        context = ""

        for result in worker_results:
            context += f"""
            Worker: {result['worker']}
            Task: {result['task']}
            Output:
            {result['output']}
            """

        prompt = f"""
        User Request:
        {user_input}

        Worker Results:
        {context}

        Create the final answer.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def run(self, user_input):

        print("\nCreating Plan...\n")

        plan = self.create_plan(user_input)

        print(plan)

        print("\nExecuting Workers...\n")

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

    agent = SupervisorAgent()

    while True:

        user_input = input("\nUser: ")

        if user_input.lower() == "exit":
            break

        answer = agent.run(user_input)

        print("\nAI Supervisor:")
        print(answer)


if __name__ == "__main__":
    main()

Example input:

Explain Artificial Intelligence and write a short summary.

Possible supervisor plan:

worker: research
task: Explain Artificial Intelligence

worker: writer
task: Write a short summary of Artificial Intelligence

This demonstrates the core supervisor-worker architecture before moving on to more advanced patterns such as parallel workers, hierarchical supervisors, or worker-to-worker communication.

├── SPECIALIST AGENTS (6 files)
│   ├── 15_web_search_agent.py
│   ├── 16_rag_agent.py

These names usually refer to two different specialist-agent patterns.

15_web_search_agent.py

Purpose:

Agent can answer questions by searching the web.
Uses a search tool as an external knowledge source.
Good for current events, recent information, facts not present in the model.

Architecture:

User
  │
  ▼
Web Search Agent
  │
  ├── Search Tool
  │
  └── LLM
  │
  ▼
Final Answer

Simple example:

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class SearchTool:

    def search(self, query):
        return f"Search results for: {query}"


class WebSearchAgent:

    def __init__(self):
        self.search_tool = SearchTool()

    def run(self, user_input):

        search_results = self.search_tool.search(
            user_input
        )

        prompt = f"""
        User Question:
        {user_input}

        Search Results:
        {search_results}

        Answer the question using the search results.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text


agent = WebSearchAgent()

print(
    agent.run(
        "What is artificial intelligence?"
    )
)