# Terminal commands (PowerShell, inside LangChain_Prompts):
# 1. .\venv\Scripts\Activate.ps1
# 2. streamlit run prompt_ui.py
# 3. Stop server: Ctrl + C

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    timeout=90,
    max_retries=1,
)

st.header("Research Tool")

user_input = st.text_input("Enter your prompt")

if st.button("Summarize"):
    if user_input.strip():
        try:
            with st.spinner("Generating response...", show_time=True):
                st.write_stream(chunk.text for chunk in model.stream(user_input) if chunk.text)
        except Exception as e:
            st.error(f"Request failed: {e}")
    else:
        st.warning("Please enter a prompt first.")
