from openai import OpenAI
import math

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"



class CalculatorTool:

    def run(self, query):
        try:
            result = eval(
                query,
                {"__builtins__": {}},
                {
                    "sqrt": math.sqrt,
                    "pow": pow,
                    "abs": abs
                }
            )

            return str(result)

        except Exception as e:
            return f"Calculation error: {e}"


class SearchTool:

    def run(self, query):
        return f"Search results for: {query}"

class WeatherTool:

    def run(self, query):
        return "Weather service not connected."




class RouterAgent:
    def __init__(self):
        self.calculator= CalculatorTool()
        self.search=SearchTool()
        self.weather = WeatherTool()

    def route(self,user_input):
        prompt=f"""
        you are a routing system.
        
        available tools:

1. calculator
   - arithmetic
   - equations
   - math operations

2. weather
   - weather forecasts
   - temperature
   - climate

3. search
   - factual lookup
   - information retrieval

4. chat
   - general conversation

return only one word :
calculator
weather
search
chat

user:
{user_input}
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text.strip().lower()
    
    def chat(self,user_input):
        response = client.responses.create(
            model=MODEL,
            input=user_input
        )
        return response.output_text

    def handle_request(self,user_input):

        route = self.route(user_input)

        print(f"\n selected tool :{route}")

        if route =="calculator":
            return self.calculator.run(user_input)

        elif route == "search":
            return self.search.run(user_input)

        elif route == "weather":
            return self.weather.run(user_input)

        else:
            return self.chat(user_input)
        


def main():
    agent = RouterAgent()

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            break

        response = agent.handle_request(user_input)

        print("\nLLM-AI → ", response)
        print("=" * 60)

if __name__ == "__main__":
    main()