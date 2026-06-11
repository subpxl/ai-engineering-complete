import json
import os
from typing import List,Dict

from openai import OpenAI

client=OpenAI(
        base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but ignored
)

MODEL="qwen3:4b-instruct"
MEMORY_FILE="long_term_memory.json"


class LongTermMemory:
    def __init__(self,filepath=MEMORY_FILE):
        self.filepath=filepath
        self.memories=self._load()

    def _load(self)->List[str]:
        if not os.path.exists(self.filepath):
            return []
        
        try:
            with open(self.filepath,"r",encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
        
    def save(self):
        with open(self.filepath,"w",encoding="utf-8") as f:
            json.dump(self.memories,f,indent=2,ensure_ascii=False)

    def add_memory(self,memory):
        memory=memory.strip()

        if memory and memory not in self.memories:
            self.memories.append(memory)
            self.save()

    def get_memories(self)->List[str]:
        return self.memories
    
    def search(self,query,limit=5)->List[str]:
        query_words=set(query.lower().split())

        scored =[]

        for memory in self.memories:
            memory_words=set(memory.lower().split())
            score=len(query_words.intersection(memory_words))

            if score >0:
                scored.append((score,memory))

        scored.sort(reverse=True)

        return [memory for _,memory in scored[:limit]]
    
class Agent:
    def __init__(self):
        self.memory=LongTermMemory()

    def remember(self,fact):
        self.memory.add_memory(fact)

    def respond(self,user_input):
        relevant_memories=self.memory.search(user_input)
        memory_context="\n".join(
            f"- {item}" for item in relevant_memories)
        
        system_prompt = f"""
You are an AI assistant.

Relevant long-term memories:

{memory_context}

Use the memories when useful.
"""
        response =client.responses.create(
            model=MODEL,
            input=[
                {
                    "role": "system",
                    "content": system_prompt,                    
                },
                 {
                    "role": "user",
                    "content": user_input,
                },               
            ]
        )

        return response.output_text

    def run(self):
        print("Long-Term Memory Agent")
        print("Commands:")
        print("  remember <fact>")
        print("  memories")
        print("  exit")
        print()

        while True:
            user_input = input("You: ")

            if user_input.lower() == "exit":
                break

            if user_input.lower().startswith("remember"):
                fact = user_input[len("remember"):].strip()
                self.remember(fact)
                print("stored\n",fact)
                continue

            if user_input.lower() == "memories":
                for idx , memory in enumerate(
                    self.memory.get_memories(),
                    start=1
                ):
                    print(f"{idx}. {memory}")
                print()
                continue
            
            answer = self.respond(user_input)
            print(f"\nagent {answer}\n")

if __name__=="__main__":
    Agent().run()