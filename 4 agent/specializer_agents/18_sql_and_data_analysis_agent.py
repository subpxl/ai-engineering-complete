from openai import OpenAI
import sqlite3

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3:4b-instruct"


class SQLDataAnalysisAgent:

    def __init__(self, db_path="sales.db"):
        self.conn = sqlite3.connect(db_path)

    def get_schema(self):

        cursor = self.conn.cursor()

        cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        """)

        tables = cursor.fetchall()

        schema = ""

        for table in tables:

            table_name = table[0]

            cursor.execute(
                f"PRAGMA table_info({table_name})"
            )

            columns = cursor.fetchall()

            schema += f"\nTable: {table_name}\n"

            for col in columns:
                schema += (
                    f"{col[1]} ({col[2]})\n"
                )

        return schema

    def generate_sql(self, question):

        schema = self.get_schema()

        prompt = f"""
    You are an SQLite expert. You ONLY write SQLite-compatible SQL.

    IMPORTANT RULES:
    - Use SQLite syntax only (no DESCRIBE, no SHOW TABLES, no backtick identifiers)
    - To see tables: SELECT name FROM sqlite_master WHERE type='table'
    - To see columns: PRAGMA table_info(table_name)
    - Output raw SQL only — no markdown, no explanation, no code fences

    Database schema:
    {schema}

    Question: {question}

    SQL:"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        sql = response.output_text.strip()

        # Strip markdown fences if model ignores instructions
        if "```sql" in sql:
            sql = sql.split("```sql")[1].split("```")[0]
        elif "```" in sql:
            sql = sql.split("```")[1].split("```")[0]

        # Strip inline comments and <think> tags (some models emit these)
        lines = []
        for line in sql.splitlines():
            stripped = line.strip()
            if stripped.startswith("--") or stripped.startswith("<think>"):
                continue
            lines.append(line)
        sql = "\n".join(lines).strip()

        return sql

    def execute_sql(self, sql):

        cursor = self.conn.cursor()

        cursor.execute(sql)

        rows = cursor.fetchall()

        columns = []

        if cursor.description:
            columns = [
                desc[0]
                for desc in cursor.description
            ]

        return columns, rows

    def analyze_results(
        self,
        question,
        sql,
        columns,
        rows
    ):

        prompt = f"""
User Question:
{question}

SQL Used:
{sql}

Columns:
{columns}

Rows:
{rows}

Explain the results clearly.
"""

        response = client.responses.create(
            model=MODEL,
            input=prompt
        )

        return response.output_text

    def run(self, question):

        print("\nGenerating SQL...\n")

        for attempt in range(3):
            sql = self.generate_sql(question)
            print(f"SQL (attempt {attempt + 1}):")
            print(sql)

            try:
                columns, rows = self.execute_sql(sql)
                break
            except sqlite3.OperationalError as e:
                print(f"\nSQL Error: {e}")
                if attempt == 2:
                    return f"Failed after 3 attempts. Last error: {e}"
                # Feed the error back into the next prompt
                question = (
                    f"{question}\n\n"
                    f"Previous attempt failed with: {e}\n"
                    f"Bad SQL was: {sql}\n"
                    f"Fix it and try again."
                )
        else:
            return "Could not generate valid SQL."

        print("\nRaw Results:")
        print(rows)

        analysis = self.analyze_results(question, sql, columns, rows)
        return analysis

def main():

    agent = SQLDataAnalysisAgent()

    while True:

        question = input(
            "\nAsk about the database: "
        )

        if question.lower() == "exit":
            break

        result = agent.run(question)

        print("\nAnalysis:")
        print(result)


if __name__ == "__main__":
    main()