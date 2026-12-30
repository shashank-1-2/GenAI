# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 6_runnable_passthrough.py

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Tell one short, clean joke about {topic}.",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Explain why this joke is funny in 2 sentences:\n{joke}",
    input_variables=["joke"],
)

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel(
    {
        "joke": RunnablePassthrough(),
        "explanation": RunnableSequence(
            lambda joke: {"joke": joke},
            prompt2,
            model,
            parser,
        ),
    }
)

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
result = final_chain.invoke({"topic": "compilers"})
print(result)