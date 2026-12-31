# Terminal commands (PowerShell, inside LangChain_TextSplitter):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-text-splitters
# 4. python 2_text_structure_based.py

from langchain_text_splitters import RecursiveCharacterTextSplitter

text = (
    "Did you know? Paragraph breaks (\\n\\n) are usually the cleanest first cut in RAG ingestion.\n\n"
    "Did you know? RecursiveCharacterTextSplitter falls back from paragraphs to lines, spaces, and characters only when a block still exceeds chunk_size.\n\n"
    "Did you know? Small overlap values reduce duplicate embeddings while keeping cross-chunk pronouns understandable."
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=160,
    chunk_overlap=25,
)

chunks = splitter.split_text(text)
print("Total chunks:", len(chunks))
for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ---\n{chunk}")