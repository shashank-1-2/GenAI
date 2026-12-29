# Terminal commands (PowerShell, inside LangChain_Prompts):
# 1. .\venv\Scripts\Activate.ps1
# 2. python chatBot.py
# 3. Type 'exit' to quit

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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

chat_history = [
    SystemMessage(content="You are a helpful AI assistant.")
]

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))

    try:
        result = primary_model.invoke(chat_history)
    except Exception:
        result = fallback_model.invoke(chat_history)

    chat_history.append(AIMessage(content=result.text))
    print("AI:", result.text)
