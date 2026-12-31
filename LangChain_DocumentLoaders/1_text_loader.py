# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-community
# 4. python 1_text_loader.py

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
parser = StrOutputParser()

prompt = PromptTemplate(
    template="Summarize the following internship experience in 3 bullet points:\n{text}",
    input_variables=["text"],
)

loader = TextLoader("internship.txt", encoding="utf-8")
docs = loader.load()

print(type(docs))
print(len(docs))
print(docs[0].metadata)

chain = prompt | model | parser
print(chain.invoke({"text": docs[0].page_content}))