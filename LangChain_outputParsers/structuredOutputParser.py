# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. .\venv\Scripts\Activate.ps1
# 2. python structuredoutputparser.py

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)


class FactSheet(BaseModel):
    fact_1: str = Field(description="First key fact about the topic")
    fact_2: str = Field(description="Second key fact about the topic")
    fact_3: str = Field(description="Third key fact about the topic")


parser = JsonOutputParser(pydantic_object=FactSheet)

template = PromptTemplate(
    template="Give 3 short facts about {topic}.\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke({"topic": "Formula 1 racing"})
print(result)
