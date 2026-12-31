# Terminal commands (PowerShell, inside LangChain_TextSplitter):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-text-splitters
# 4. python 1_length_based.py

from langchain_text_splitters import CharacterTextSplitter

text = (
    "Did you know? CharacterTextSplitter measures chunks by length, not meaning. "
    "Setting chunk_overlap preserves boundary words between adjacent windows, "
    "which helps retrievers keep short definitions intact across splits."
)

splitter = CharacterTextSplitter(
    chunk_size=110,
    chunk_overlap=20,
    separator="",
)

chunks = splitter.split_text(text)
print("Total chunks:", len(chunks))
for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ---\n{chunk}")