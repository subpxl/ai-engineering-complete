"""
01_llm_vs_workflow_vs_agent.py

Demonstrates:
1. LLM
2. Workflow
3. Agent

Install:
pip install openai

Set:
export OPENAI_API_KEY="your_api_key"
"""

from openai import OpenAI

client=OpenAI(
        base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but ignored
)

MODEL_NAME="qwen3:4b-instruct"

def llm_example(question):

    response = client.responses.create(model=MODEL_NAME,input=question)
    
    return response.output_text


def summarize(text):
    response = client.responses.create(
        model=MODEL_NAME,
        input=f"summarize this text in 3 bulet points: \n\n{text}"
    )
    return response.output_text

def extract_action_itms(summary):
    response=client.responses.create(
        model=MODEL_NAME,
        input=f"extract action items from:\n\n{summary}"
    )

def workflow_example(text):
    summary=summarize(text)

    actions = extract_action_itms(summary)

    return {
        "summary":summary,
        "actions":actions
    }

def search_knowledge_base(query):

    database={
        "python":"python is a highlevel programing language",
        "agent":"an agent can reeason , plan and use tools"
    }

    for key,value in database.items():
        if key.lower() in query.lower():
            return value
    
    return "no information found"

def agent_example(user_query):

    print("\n agent thinking...")

    if "what is "in user_query.lower():
        print("decision usersearch tool")

        tool_result=search_knowledge_base(user_query)

        response = client.responses.create(
            model=MODEL_NAME,
            input=f"""
                user question :{user_query}

                tool result:
                {tool_result}
                answer the user using the tool result.
            """
        )
        return response.output_text
    else:
        print("deciion :answer directly")
        response = client.responses.create(
            model=MODEL_NAME,
            input=user_query
        )
        return response.output_text
    

if __name__=="__main__":
    print("-"*60)
    print("llm example")
    print("-"*60)

    answer=llm_example(
                "What are the benefits of learning Python?"
    )

    print(answer)

    print("\n" + "=" * 60)
    print("WORKFLOW EXAMPLE")
    print("=" * 60)

    report = """
    The engineering team completed the API integration.
    Testing is still pending.
    Documentation must be updated before release.
    Customer review meeting is scheduled next week.
    """

    workflow_result=workflow_example(report)        

    print("\nSummary:")
    print(workflow_result["summary"])

    print("\nActions:")
    print(workflow_result["actions"])

    print("\n" + "=" * 60)
    print("AGENT EXAMPLE")
    print("=" * 60)

    result = agent_example(
        "What is an agent?"
    )

    print(result)