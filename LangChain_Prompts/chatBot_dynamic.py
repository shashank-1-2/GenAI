# Terminal commands (PowerShell, inside LangChain_Prompts):
# 1. .\venv\Scripts\Activate.ps1
# 2. python chatBot_dynamic.py
# 3. Type 'exit' to quit

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

primary_model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)
fallback_model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    max_retries=1,
)

# Ask for the dynamic system instruction once before the loop
system_prompt = input("System role (e.g. You are a helpful physics tutor): ").strip()
if not system_prompt:
    system_prompt = "You are a helpful AI assistant."

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
    ]
)

chat_history = []

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    messages = prompt_template.format_messages(
        system_prompt=system_prompt,
        chat_history=chat_history,
        user_input=user_input,
    )

    try:
        result = primary_model.invoke(messages)
    except Exception:
        result = fallback_model.invoke(messages)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=result.text))

    print("AI:", result.text)
