# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 2_simple_llm_app.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)

prompt = PromptTemplate(
    template="Suggest a catchy blog title about {topic}",
    input_variables=["topic"],
)

chain = prompt | model | StrOutputParser()

topic = input("Enter a topic: ")
title = chain.invoke({"topic": topic})
print("Generate Blog Title: ", title)