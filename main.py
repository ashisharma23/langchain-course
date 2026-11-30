from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient # --> Implementation:01
from langchain_tavily import TavilySearch

tavily = TavilyClient() # --> Implementation:01


@tool # 
def search(query: str) -> str: #--> Implementation:01
    """
    Tool that searches over internet.
    Args:
        query : The query to search for
    Returns:
        The search result.
    """
    print(f"Searching for {query}")
    return tavily.search(query)


llm = ChatOpenAI(model="gpt-5", temperature=0)
# tools = [search] --> Implementation:01
tools = [TavilySearch()] 
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="Search for 3 job posting stating `langchain` as requirements in Melbourne, Australia and list their details "
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
