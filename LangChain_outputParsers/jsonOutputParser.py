# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. .\venv\Scripts\Activate.ps1
# 2. python jsonOutputParser.py

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)

parser = JsonOutputParser()

template1 = PromptTemplate(
    template="Give me the name, age, and city of a fictional person.\n{format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template1 | model | parser

result = chain.invoke({})
print(result)
print(type(result))
