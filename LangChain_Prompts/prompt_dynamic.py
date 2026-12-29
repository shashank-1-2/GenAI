# Terminal commands (PowerShell, inside LangChain_Prompts):
# 1. .\venv\Scripts\Activate.ps1
# 2. streamlit run prompt_dynamic.py
# 3. Stop server: Ctrl + C

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    timeout=90,
    max_retries=1,
)

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
)

template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}

1. Mathematical Details: Include relevant equations or intuition where appropriate.
2. Analogies: Use relatable analogies to make complex concepts clear.
If certain information is not available in the paper, respond with "Insufficient information available" instead of guessing.
""",
    input_variables=["paper_input", "style_input", "length_input"],
    validate_template=True,
)

if st.button("Summarize"):
    prompt = template.invoke(
        {
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input,
        }
    )
    try:
        with st.spinner("Generating summary...", show_time=True):
            st.write_stream(
                chunk.text for chunk in model.stream(prompt) if chunk.text
            )
    except Exception as e:
        st.error(f"Request failed: {e}")
