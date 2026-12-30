# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 5_runnable_parallel.py

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
parser = StrOutputParser()

tweet_prompt = PromptTemplate(
    template="Write a concise tweet (under 240 chars) about {topic}.",
    input_variables=["topic"],
)
linkedin_prompt = PromptTemplate(
    template="Write a short LinkedIn post with 2 takeaways about {topic}.",
    input_variables=["topic"],
)

parallel_chain = RunnableParallel(
    {
        "tweet": tweet_prompt | model | parser,
        "linkedin": linkedin_prompt | model | parser,
    }
)

output = parallel_chain.invoke({"topic": "AI"})
print("TWEET:\n", output["tweet"])
print("\nLINKEDIN:\n", output["linkedin"])