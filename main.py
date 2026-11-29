import os

from dotenv import load_dotenv

load_dotenv()


def main():
    print(
        "Hello from langchain-course!- LangChain & LangGraph AI Engineer: Agents, Agentic RAG & MCP"
    )
    print(f"OPENAI_API_KEY set: {bool(os.getenv('OPENAI_API_KEY'))}")


if __name__ == "__main__":
    main()
