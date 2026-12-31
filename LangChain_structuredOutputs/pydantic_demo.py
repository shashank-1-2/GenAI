# Terminal commands (PowerShell, inside LangChain_StructuredOutputs):
# 1. .\venv\Scripts\Activate.ps1
# 2. python pydantic_demo.py
# 3. Type 'exit' to quit

from typing import Optional
from pydantic import BaseModel, EmailStr, Field

class Student(BaseModel):
    name: str = 'Shashank'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(default=8.78, ge=0.0, le=10.0, description="Cumulative GPA")

new_student = { "age":"23",
                "email":"btech10675.23@bitmesra.ac.in"}

student = Student(**new_student)
print(student)