# Terminal commands (PowerShell, inside LangChain_StructuredOutputs):
# 1. .\venv\Scripts\Activate.ps1
# 2. python with_structured_output_json.py 
# 3. Type 'exit' to quit

import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2
)


with open("json_schema.json", "r", encoding="utf-8") as schema_file:
    student_schema = json.load(schema_file)

structured_model = model.with_structured_output(student_schema)

result = structured_model.invoke("Extract details: Shashank is 23 years old.")
print(result)