from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "qwen3:4b-instruct"


class LLMJudgeAgent:

    def generate_candidates(self,question):
        candidates=[]
        for i in range(3):
            response = client.responses.create(
                model=MODEL,
                input=f"""
                question:
                {question}

                provide a high-quality answer.
                """
            )

            candidates.append(response.output_text)

        return candidates

    def judge_answer(self,question,candidate_answers):
        formatted_candidates=""
        for  i , candidate in enumerate(candidate_answers,start=1):
            formatted_candidates+=f"""
            candidate {i}:
            {candidate}

            """
            prompt = f"""
            you are an expert evaluator.

            question:
            {question}

            candidate answers:
            {formatted_candidates}

            evaluate each candidate on:
            1 accuracy
            2 completeness
            3 clarity

            give a score out of 10.

            at the end write:
            winner: candidate x
            """
            response = client.responses.create(
                model=MODEL,
                input=prompt
            )
            return response.output_text
        
    def final_answer(self,question,candidates,judgement):
        prompt=f"""
        question:
        {question}

        candidate answer :
        {chr(10).join(candidates)}

        judge evaluation:
        {judgement}

        return the best final answer.
        """

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def solve(self,question):
        print("\n generating candidates...\n")

        candidates = self.generate_candidates(question)

        for i , candidate in enumerate(candidates,start=1):
            print(f"candidate {i}")
            print("-"*50)
            print(candidate)
            print()

        print("\njudgng candidates.\n")

        judgement = self.judge_answer(
            question,
            candidates
        )

        print("judgement")
        print("-"*50)
        print(judgement)

        print("\n producing the final answer...\n")

        answer = self.final_answer(
            question,
            candidates,
            judgement
        )

        return answer


def main():
    agent = LLMJudgeAgent()

    while True:
        question = input("\n question (or exit): ")

        if question.lower()=="exit":
            break

        answer = agent.solve(question)

        print("\nfinal answer")
        print("-"*50)
        print(answer)
        print("="*50)

if __name__=="__main__":
    main()