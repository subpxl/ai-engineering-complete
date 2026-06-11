"""
05_react_agent.py

Demonstrates:
1. ReAct (Reason + Act)
2. Tool Usage
3. Multi-step Agent Loop
4. Observation-Based Reasoning

Install:
pip install openai

Set:
export OPENAI_API_KEY="your_api_key"
"""

import json
from openai import OpenAI

client=OpenAI(
        base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but ignored
)

MODEL_NAME="qwen3:4b-instruct"


# ============================================================
# Tools
# ============================================================


def get_weather(city):
    weather_db = {
        "tokyo": "22°C and rainy",
        "london": "15°C and cloudy",
        "paris": "18°C and sunny"
    }

    return weather_db.get(
        city.lower(),
                "Weather information unavailable"

    )

TOOLS=[
    {
        "type":"function",
        "name":"get_weather",
        "description":"get current weather for a city",
        "parameters":{
            "type":"object",
            "properties":{
                "city":{
                    "type":"string"
                }
            },
            "required":["city"]
        }
    }
]

# ============================================================
# ReAct Agent
# ============================================================

def react_agent(user_query):
    response = client.responses.create(
        model=MODEL_NAME ,
        input=user_query,
        tools=TOOLS
    )

    while True:
        tool_calls = [
            item for item in response.output if item.type=="function_call"
        ]

        if not tool_calls:
            return response.output_text
        
        tool_outputs=[]

        for call in tool_calls:
            print("\n [reason]")
            print(f"need tool: {call.name}")

            arguments = json.loads(call.arguments)

            if call.name=="get_weather":
                result = get_weather(
                    arguments["city"]
                )

                print("[Action]")
                print(f"Calling weather tool")

                print("[Observation]")
                print(result)

                tool_outputs.append(
                    {
                        "type":"function_call_output",
                        "call_id":call.call_id,
                        "output":result
                    }
                )

        response =client.responses.create(
            model=MODEL_NAME,
            previous_response_id=response.id,
            input=tool_outputs
        )



# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    question = """
    What is the weather in Tokyo?
    Should I carry an umbrella?
    what is 2 +56?
    """
    answer = react_agent(question)

    print("\nFinal Answer:")
    print(answer)