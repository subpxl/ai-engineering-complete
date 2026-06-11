"""
04_prompt_chaining.py

Demonstrates:
1. Prompt Chaining
2. Multi-step Reasoning
3. Sequential LLM Calls
4. Passing Outputs Between Steps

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

# ============================================================
# Utility
# ============================================================

def call_llm(prompt):
    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt
    )

    return response.output_text


# ============================================================
# Chain Step 1
# ============================================================

def summarize_article(article):

    prompt=f"""
    summarize the following artice in 5 bullet points.
    
    Article:
    {article}
"""
    return call_llm(prompt)

# ============================================================
# Chain Step 2
# ============================================================

def extract_key_insights(summary):

    prompt=f"""
    from the following summary,
    extract the 3 most important insights.

    summary:
    {summary}
"""
    return call_llm(prompt)


# ============================================================
# Chain Step 3
# ============================================================

def create_action_plan(insights):
    prompt=f"""
    create an action plan base on these insights.

    Insights:
    {insights}
"""
    return call_llm(prompt)


# ============================================================
# Full Prompt Chain
# ============================================================

def prompt_chain(article):
    print("step 1 summazrizing...\n")

    summary = summarize_article(article)

    print(summary)

    print("\n" + "=" * 60 + "\n")

    print("step 2 extracting insights..\n")

    insights = extract_key_insights(summary)

    print(insights)
    print("\n" + "=" * 60 + "\n")

    print("step 3 :creating action plan...\n")

    action_plan = create_action_plan(insights)

    return {
        "summary":summary,
        "insights":insights,
        "action_plan":action_plan
    }


# ============================================================
# Main
# ============================================================

if __name__=="__main__":
    article = """
    Artificial intelligence is increasingly being used
    across industries. Organizations adopting AI are
    seeing gains in productivity and automation.
    However, successful adoption requires employee
    training, strong governance, and continuous
    monitoring of AI systems.
    """
        
    result = prompt_chain(article)
    print(result["action_plan"])