# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python sequential_chain.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="generate a detailed report on {topic}.",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Extract the 5 most important points from the following text:\n{text}",
    input_variables=["text"],
)

chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({"topic": "Formula 1 racing"})
print(result)