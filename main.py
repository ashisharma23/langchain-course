import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv()

# "provider:model" strings understood by init_chat_model
MODELS = ["ollama:gpt-oss:20b", "ollama:gemma3:12b", "openai:gpt-5"]
DEFAULT_MODEL = MODELS[2]


def select_model() -> str:
    """Return the entry of MODELS the user wants; DEFAULT_MODEL if no choice."""
    # TODO(you): let the user pick, and decide what an invalid choice does
    ## return "ollama:gpt-oss:20b" -> This on my machine [ Macbook M3 Pro 18GB RM - providing halluncating answers for other leaders not albert. ]
    return DEFAULT_MODEL


def main():
    print(""" Hello from langchain-course! - 
        LangChain & LangGraph AI Engineer: Agents, Agentic RAG & MCP""")

    information = f"""Albert Einstein[a] (14 March 1879 - 18 April 1955) was a
    German-born theoretical physicist best known for developing the theory of relativity.
    Einstein also made important contributions to quantum theory.[1][5] 
    His massenergy equivalence formula E = mc2, which arises from special relativity, 
    has been called "the world's most famous equation".[6] He received the 1921 Nobel Prize in Physics 
    for "his services to theoretical physics, and especially for his discovery of the law of the photoelectric effect"""

    summary_template = """ Given the information {input_var1} about a person I want you to create :
    1. A short summary.
    2. Two interesting facts about them.
    3. In which city were they born?
    4. When did they die?
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["input_var1"], template=summary_template
    )

    llm = init_chat_model(select_model(), temperature=0)
    summary_chain = summary_prompt_template | llm
    response = summary_chain.invoke({"input_var1": information})
    print(response)


if __name__ == "__main__":
    main()
