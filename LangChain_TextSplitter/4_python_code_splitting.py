# Terminal commands (PowerShell, inside LangChain_TextSplitter):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-text-splitters
# 4. python 4_python_code_splitting.py

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

code = '''# Did you know? AST/language-aware code splitters avoid breaking a function header from its body.

def did_you_know_overlap() -> str:
    """Did you know? Chunk overlap acts like a sliding window for context."""
    return "Keep overlap smaller than chunk_size."


class PipelineStats:
    """Did you know? Grouping small helpers into focused chunks lowers retrieval noise."""

    def summary(self) -> str:
        return "LCEL | Runnables | Splitters"
'''

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=190,
    chunk_overlap=0,
)

chunks = splitter.split_text(code)
print("Total chunks:", len(chunks))
for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ---\n{chunk}")