# Terminal commands (PowerShell, inside LangChain_TextSplitter):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-text-splitters
# 4. python 3_markdown_splitting.py

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

text = """# Chunking Quick Facts

Did you know? Markdown splitters prioritize headings (`#`, `##`) before falling back to blank lines.

## Retrieval Tip
Did you know? Keeping a section heading near its bullets improves citation accuracy in RAG answers.

## Overlap Trade-off
Did you know? Zero overlap can work for short, self-contained reference cards.
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=180,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)
print("Total chunks:", len(chunks))
for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ---\n{chunk}")