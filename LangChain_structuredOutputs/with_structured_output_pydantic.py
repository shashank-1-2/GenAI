# Terminal commands (PowerShell, inside LangChain_StructuredOutputs):
# 1. .\venv\Scripts\Activate.ps1
# 2. python with_structured_output_pydantic.py
# 3. Type 'exit' to quit

from typing import Literal, Optional
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)

class Review(BaseModel):
    key_themes: list[str] = Field(description="Key themes discussed in the review")
    summary: str = Field(description="Brief summary of the review")
    sentiment: Literal["pos", "neg", "neu"] = Field(description="Sentiment label") 
    pros: Optional[list[str]] = Field(default=None, description="List of pros")
    cons: Optional[list[str]] = Field(default=None, description="List of cons")
    name: Optional[str] = Field(default=None, description="Reviewer name if mentioned")

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("Great camera and speed, average one-handed grip, overpriced.")
print(result)