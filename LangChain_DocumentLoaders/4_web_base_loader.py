# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install pypdf
# 3. pip install beautifulsoup4
# 4. python 4_web_base_loader.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
os.environ.setdefault("USER_AGENT", "LangChainLearningBot/1.0")

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
parser = StrOutputParser()

prompt = PromptTemplate(
    template="Answer the following question:\n{question}\n\nBased on the text below:\n{text}",
    input_variables=["question", "text"],
)

url = "https://en.wikipedia.org/wiki/Field-programmable_gate_array"
loader = WebBaseLoader(url)
docs = loader.load()

chain = prompt | model | parser
print(
    chain.invoke(
        {
            "question": "What are the main building blocks of an FPGA?",
            "text": docs[0].page_content[:6000],
        }
    )
)