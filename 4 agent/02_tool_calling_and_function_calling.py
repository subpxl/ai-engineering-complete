"""
02_tool_calling_and_function_calling.py

Demonstrates:
1. Tool Calling
2. Function Calling
3. Executing tools
4. Returning tool results back to the model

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
# Local Tool
# ============================================================


def get_weather(city: str):
    """
    Simulated weather API.
    """

    weather_data = {
        "london": "15°C, Cloudy",
        "paris": "18°C, Sunny",
        "tokyo": "22°C, Rainy",
        "mumbai": "32°C, Humid"
    }

    return weather_data.get(
        city.lower(),
        "Weather data unavailable"
    )

# ============================================================
# Tool Schema
# ============================================================

TOOLS  = [
    {
        "type":"function",
        "name":"get_weather",
        "description":"get current weather for a city",
        "parameters":{
            "type":"object",
            "properties":{
                "city":{
                    "type":"string",
                    "description":"City Name"
                }
            },
            "required":["city"]
        }
    }
]

# ============================================================
# Tool Calling Example
# ============================================================

def run_tool_calling(user_query):
    response = client.responses.create(
        model=MODEL_NAME,
        input=user_query,
        tools=TOOLS
    )

    print("\n---model response---")

    for item in response.output:
        if item.type=="function_call":
            print(f"\nTool selected: {item.name}")

            arguments = json.loads(item.arguments)

            print("arguements:",arguments)

            if item.name=="get_weather":
                tool_result=get_weather(
                    arguments["city"]
                )

                print("tool result:",tool_result)

                final_response=client.responses.create(
                    model=MODEL_NAME,
                    previous_response_id=response.id,
                    input=[
                        {
                            "type":"function_call_output",
                            "call_id":item.call_id,
                            "output":tool_result
                        }
                    ]
                )

                return final_response.output_text
            
# ============================================================
# Main
# ============================================================

if __name__=="__main__":
    query="what is the weather in tokyo today?"

    answer=run_tool_calling(query)

    print("\n final answer")
    print(answer)