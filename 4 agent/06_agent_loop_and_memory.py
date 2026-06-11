from typing import List,Dict
from openai import OpenAI

client=OpenAI(
        base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but ignored
)

MODEL="qwen3:4b-instruct"


class ConversationMemory:
    def __init__(self,max_messages=10):
        self.max_messages=max_messages
        self.messages: List[Dict[str, str]] = []

    def add(self,role,content):
        self.messages.append(
            {
                "role":role,
                "content":content
            }
            )
        if len(self.messages)>self.max_messages:
            self.messages=self.messages[-self.max_messages:]

    def get_messages(self):
        return self.messages
    

class Agent:
    def __init__(self):
        self.memory=ConversationMemory()

    def think(self,user_input):
        self.memory.add("user",user_input)

        messages=[
            {
                "role":"system",
                "content":(
                    "You are a helpful AI agent. "
                    "Use conversation history to maintain context."
                )
            }
        ]

        messages.extend(self.memory.get_messages())

        response = client.responses.create(
            model=MODEL,
            input=messages
        )

        answer=response.output_text
        self.memory.add("assistant",answer)

        return answer
    
    def run(self):
        print("Agent started.")
        print("Type 'exit' to quit.\n")

        while True:
            user_input = input("you: ")
            if user_input.lower()in {"exit","quit"}:
                print("goodbye")
                break

            try:
                response =self.think(user_input)
                print(f"\nagent : {response}\n")
            
            except Exception as e:
                print(f"\nError: {e}\n")

if __name__=="__main__":
    agent =Agent()
    agent.run()