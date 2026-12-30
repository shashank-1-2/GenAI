# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 8_runnable_branch.py

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Write a report on {topic}.",
    input_variables=["topic"],
)
summary_prompt = PromptTemplate(
    template="Summarize this report in 3 bullet points:\n{report}",
    input_variables=["report"],
)

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (
        lambda text: len(text.split()) > 120,
        RunnableLambda(lambda text: {"report": text}) | summary_prompt | model | parser,
    ),
    RunnablePassthrough() if False else RunnableLambda(lambda text: text),
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke({"topic": "RISC-V vs ARM"}))