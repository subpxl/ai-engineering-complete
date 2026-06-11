from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class TreeOgThoughtsAgent:

    def generate_thoughts(self,problem,num_thoughts=3):
        prompt=f"""
        probem:
        {problem}

        generate {num_thoughts} different approaches to solve this problem.

        format:
        
        approach 1:
        <short description of approach1>

        approach 2:
        <short description of approach2>

        approach 3:
        <short description of approach3>

        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )
        return response.output_text
    
    def evaluate_thoughts(self,problem,thoughts):
        prompt=f"""
        problem:
        {problem}

        candidate approaches:
        {thoughts}

        evaluate each approach.

        give:
        - strenght
        - weakness
        - score from 1 to 10

        choose the best approach
        """
        response = client.responses.create(
            model=MODEL,
            input=prompt,
        )

        return response.output_text

    def solve_with_best_thought(self,problem,thoughts,evaluation):
        prompt=f"""
        problem:
        {problem}

        candidate approaches:
        {thoughts}

        evauation:
        {evaluation}

        use the best approach and provide the final answer
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt,
        )

        return response.output_text

    def solve(self,problem):
        print("\ngenerating candidate thoughts...\n")

        thoughts=self.generate_thoughts(problem)

        print("thoughts")
        print("-"*50)
        print(thoughts)

        print("\n evaluating thoughts...\n")

        evaluation= self.evaluate_thoughts(
            problem,
            thoughts
        )

        print("evaluation")
        print("-"*50)
        print(evaluation)

        print("\n generatig final answer...\n")
        
        final_answer=self.solve_with_best_thought(problem,thoughts,evaluation)
        
        return final_answer


def main():
    agent = TreeOgThoughtsAgent()

    while True:
        problem = input("\nproblem (or exit)" )
        if problem.lower()=="exit":
            break

        answer=agent.solve(problem)
        print("\nfinal answer")
        print("-"*50)
        print(answer)

if __name__=="__main__":
    main()
