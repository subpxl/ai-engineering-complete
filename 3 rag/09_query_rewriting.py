"""
09_query_rewriting.py

Goal:
- Improve retrieval quality
- Rewrite vague questions
- Expand queries with keywords
- Generate multiple search queries

Install:
pip install transformers torch
"""

from transformers import pipeline

class QueeyRewriter:
    def __init__(self):
        
        self.generator = pipeline(
            "text-generation",
            model="google/flan-t5-base"
        )

    def rewrite(self,query):
        prompt =f"""
    Rewrite the user query to make it clearer 
    and more specific for document retrival.
    
    Query:
    {query}
Rewritten Query:

    """
        
        result = self.generator(
            prompt,
            max_length=64
        )

        return result[0]["generated_text"]
    
    def expand_query(self,query):
        prompt = f"""
    Generate related keywords and concepts form document retrieval.

    Query:
    {query}

    Keywords:
    """
        
    def generate_search_queries(
            self,
            query,
            num_queries=3
    ):
        prompt=f"""
        Generate {num_queries} different search queries that could retrieve
        relevant documents.    

        Question:
        {query}

Queries:
"""
        result= self.generator(
            prompt,
            max_lenght=128
        )

        return result[0]["generated_text"]

def main():

    rewriter =QueeyRewriter()

    query = (
                "How do LLMs remember things?"
    )

    print("\nORIGINAL QUERY")
    print("=" * 60)
    print(query)

    rewritten = (
        rewriter.rewrite(query)
    )
    print("\nREWRITTEN QUERY")
    print("=" * 60)
    print(rewritten)
    expanded = (
        rewriter.expand_query(query)
    )

    print("\nEXPANDED KEYWORDS")
    print("=" * 60)
    print(expanded)

    alternatives = (
        rewriter.generate_search_queries(
            query
        )
    )
    print("\nMULTI-QUERY SEARCH")
    print("=" * 60)
    print(alternatives)


if __name__ == "__main__":
    main()

# Question
#    ↓
# Query Rewriter
#    ↓
# Retriever
#    ↓
# Reranker

# rewritten_query = rewrite(query)

# results_1 = retrieve(query)

# results_2 = retrieve(
#     rewritten_query
# )

# merged_results = combine(
#     results_1,
#     results_2
# )