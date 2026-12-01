from dotenv import load_dotenv

load_dotenv()

from typing import List

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field


class Source(BaseModel):
    """Schema of the source used by agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    response: str = Field(
        description="The response provided by the agent to user query"
    )
    sources: List[Source] = Field(
        default_factory=list,
        description="The list of sources used to generate answers",
    )


llm = ChatOpenAI(model="gpt-5", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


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
