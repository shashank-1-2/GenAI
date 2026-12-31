# Terminal commands (PowerShell, inside LangChain_StructuredOutputs):
# 1. .\venv\Scripts\Activate.ps1
# 2. python typeddict_demo.py
# 3. Type 'exit' to quit

from typing import TypedDict

class Person(TypedDict):
    name: str
    age: int

new_person: Person = {"name": "shashank", "age":"23"}
print(new_person)