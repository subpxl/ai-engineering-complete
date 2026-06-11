"""
06_prompt_templates.py

Goal:
- Learn prompt engineering for RAG
- Build reusable prompt templates
- Reduce hallucinations
- Structure retrieved context

No external libraries required
"""

from textwrap import dedent

class PromptTemplates:

    @staticmethod
    def basic_rag(context,question):

        return dedent(f"""
        Answer the quesition using the provided context.
                      
        Context:
        {context}
    
        Question:
        {question}
        """)
    
    @staticmethod
    def strict_rag(context,question):
        return dedent(f"""
        you are a question answering assistant.
                      
        rules:
        1 answer only from provided cntext
        2 donot use outside knowledge
        3 if the answer is not present, say 'i dont know based on provided context' 
                      
        context:
        {context}
        """)
    
    @staticmethod
    def  citation_rag(context,question):
        return dedent(
            f"""
            answer the question usng the context.
            include supporting evidence from the context.
            
            context:
            {context}

            format:
            Answer:
            <answer>
            
            Evidence:
            <supporting text>
            """)
    
    @staticmethod
    def step_by_step_rag(context,question):

        return dedent(f"""
        use the context below.
        think through the information carefuly and answer step by step.
                      
        context:
        {context}

        question:
        {question}




        """)
    
def build_context(retrieved_docs):
    return "\n\n".join(
        f"[document {i+1}\n{doc}]"
        for i,doc in enumerate(retrieved_docs)
    )

def main():
    retrieved_docs = [

        "Transformers use self-attention mechanisms.",

        "Large language models are built using transformer architectures.",

        "Attention helps models focus on relevant tokens."
    ]

    question=(
                "Why are transformers useful?"

    )


    context = build_context(
        retrieved_docs
    )
    prompt = (
        PromptTemplates.strict_rag(
            context=context,
            question=question
        )
    )

    print(prompt)


if __name__ == "__main__":
    main()