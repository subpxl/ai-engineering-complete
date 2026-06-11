"""
03_structured_outputs.py

Demonstrates:
1. Structured Outputs
2. Pydantic Models
3. Reliable JSON Generation
4. Parsing Responses

Install:
pip install openai pydantic

Set:
export OPENAI_API_KEY="your_api_key"
"""

from typing import List
from pydantic import BaseModel
from openai import OpenAI


client=OpenAI(
        base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but ignored
)

MODEL_NAME="qwen3:4b-instruct"
# ============================================================
# Output Schema
# ============================================================


class Task (BaseModel):
    title:str
    priority:str

class MeetingSummary(BaseModel):
    summary:str
    action_items:List[Task]

# ============================================================
# Structured Output Example
# ============================================================

def extract_meeting_info(notes:str):
    response = client.responses.parse(
        model=MODEL_NAME,
        input=f"""
        Analyze the followig meeting notes.

        Extract:
        1 a short summary
        2 action items
        3 priority for each action item
""",
text_format=MeetingSummary
    )
    return response.output_parsed

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    meeting_notes = """
    Team meeting discussion:

    - API integration completed.
    - Testing should start tomorrow.
    - Documentation needs updating.
    - Deployment planned for next Friday.
    - Sarah will prepare release notes.
    """
    result = extract_meeting_info(meeting_notes)
    print("\nSUMMARY")
    print("-" * 40)
    print(result.summary)

    print("\nACTION ITEMS")
    print("-" * 40)

    for item in result.action_items:
        print(f"Task     : {item.title}")
        print(f"Priority : {item.priority}")
        print()