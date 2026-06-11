from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class ReflectionAgent:
    
    def generate_answer(self,question):
        response = client.responses.create(
            model=MODEL,
            input=f"""
            answer the following question:
            {question}
            """
        )
        return response.output_text
    
    def reflect(self,question,answer):
        response = client.responses.create(
            model=MODEL,
            input=f"""
            question:
            {question}

            answer:
            {answer}

            review this answer.

            identify:
            1 mistakes
            2 missing information
            3 weak reasoning
            4 improvements

            be specific.
            """
        )
        return response.output_text

    def improve_answer(self,question,answer,critique):
        response = client.responses.create(
            model=MODEL,
            input=f"""
            
            question:
            {question}

            original answer:
            {answer}

            critique:
            {critique}

            rewrite the answer incorporating the critique

            return only the improved answer.
            """
        )
        return response.output_text
    
    def solve(self,question):
        print("\ngenerating initial answer...\n")

        first_answer=self.generate_answer(question)

        print("initial answer")
        print("-"*50)
        print(first_answer)

        print("\n reflecting...\n")

        critique=self.reflect(question,first_answer)

        print("crtique:")
        print("-"*50)
        print(critique)

        print("\nimproving answer...\n")

        
        final_answer=self.improve_answer(
            question,
            first_answer,
            critique
        )

        return first_answer


def main():
    agent = ReflectionAgent()
    
    while True:
        question=input("\nquestion (or exit): ")

        if question.lower()=="exit":
            break

        final_answer=agent.solve(question)

        print("final answer:")
        print("-"*50)
        print(final_answer)

        print("="*50)

if __name__ == "__main__":
    main()