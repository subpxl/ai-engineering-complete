from openai import OpenAI
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

# pip install requests
# pip install beautifulsoup4
# pip install duckduckgo-search
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class BrowserAgent:

    def search_web(self, query, max_results=5):

        results = []

        with DDGS() as ddgs:
            search_results = ddgs.text(
                query,
                max_results=max_results
            )

            for item in search_results:
                results.append({
                    "title": item["title"],
                    "url": item["href"]
                })

        return results

    def scrape_page(self, url):

        try:

            headers = {
                "User-Agent":
                "Mozilla/5.0"
            }

            response = requests.get(
                url,
                headers=headers,
                timeout=10
            )

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            for tag in soup(
                ["script", "style"]
            ):
                tag.decompose()

            text = soup.get_text(
                separator=" ",
                strip=True
            )

            return text[:5000]

        except Exception as e:
            return f"Error: {e}"

    def collect_context(self, query):

        search_results = self.search_web(query)

        context = ""

        for result in search_results:

            page_text = self.scrape_page(
                result["url"]
            )

            context += f"""

SOURCE:
{result['title']}

URL:
{result['url']}

CONTENT:
{page_text}

"""

        return context

    def answer_question(self, query):

        context = self.collect_context(query)

        prompt = f"""
You are a web research assistant.

Question:
{query}

Web Context:
{context}

Provide a factual answer.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def run(self, query):

        print("\nSearching web...\n")

        answer = self.answer_question(query)

        return answer


def main():

    agent = BrowserAgent()

    while True:

        query = input("\nQuestion: ")

        if query.lower() == "exit":
            break

        answer = agent.run(query)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()