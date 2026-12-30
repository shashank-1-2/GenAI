# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 4_runnable_sequence.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Write a short 3-sentence explanation of {topic}.",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Summarize this in one bullet point:\n{text}",
    input_variables=["text"],
)

chain = RunnableSequence(
    prompt1,
    model, 
    parser, 
    lambda text: {"text": text}, 
    prompt2, 
    model, 
    parser
)
print(chain.invoke({"topic": "AXI4-Lite interconnects"}))