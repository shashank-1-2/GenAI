# Terminal commands (PowerShell, inside LangChain_StructuredOutputs):
# 1. .\venv\Scripts\Activate.ps1
# 2. python with_structured_output_typeddict.py
# 3. Type 'exit' to quit

from typing import Annotated, Literal, Optional, TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)

class Review(TypedDict):
    key_themes: Annotated[list[str], "Key themes mentioned in the review"]
    summary: Annotated[str, "Short summary of the review"]
    sentiment: Annotated[Literal["pos", "neg", "neu"], "Overall review sentiment"]
    pros: Annotated[Optional[list[str]], "List of pros if present"]
    cons: Annotated[Optional[list[str]], "List of cons if present"]

structured_model = model.with_structured_output(Review)
review_text = (
    "The Galaxy S24 Ultra is fast with great battery life and cameras, "
    "though its weight, bloatware, and high price are drawbacks."
)
result = structured_model.invoke(review_text)
print(result)
