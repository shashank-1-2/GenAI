# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python conditional_chain.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import Literal
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)
str_parser = StrOutputParser()

class FeedbackSentiment(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Classify the feedback sentiment as positive or negative."
    )

pydantic_parser = PydanticOutputParser(pydantic_object=FeedbackSentiment)

classifier_prompt = PromptTemplate(
    template="Classify the sentiment of the following feedback.\n{feedback}\n{format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": pydantic_parser.get_format_instructions()},
)
classifier_chain = classifier_prompt | model | pydantic_parser

positive_prompt = PromptTemplate(
   template="Write a warm, concise thank-you response to this positive feedback:\n{feedback}",
    input_variables=["feedback"],
)
negative_prompt = PromptTemplate(
    template='Write a polite, actionable apology response to this negative feedback:\n{feedback}',
    input_variables=["feedback"],
)

branch_chain = RunnableBranch(
    (lambda x: x["sentiment"].sentiment == "positive", positive_prompt | model | str_parser),
    (lambda x: x["sentiment"].sentiment == "negative", negative_prompt | model | str_parser),
    RunnableLambda(lambda x: "Could not determine feedback sentiment."),
)

chain = (
    RunnableLambda(lambda feedback: {"feedback": feedback, "sentiment": classifier_chain.invoke({"feedback": feedback})}) | branch_chain
)

result = chain.invoke("Lewis hamilton is the best driver in Formula 1 history but Ferrari hasn't delivered the car to him to win the championship.")
print(result)