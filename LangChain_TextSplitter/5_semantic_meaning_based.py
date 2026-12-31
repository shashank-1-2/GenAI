# Terminal commands (PowerShell, inside LangChain_TextSplitter):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install langchain-experimental langchain-google-genai python-dotenv
# 3. pip install langchain-text-splitters
# 4. python 5_semantic_meaning_based.py

from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1,
)

sample = (
    "Did you know? SemanticChunker groups sentences with similar embeddings before cutting. "
    "Did you know? Higher breakpoint thresholds create fewer, larger chunks. "
    "Did you know? Vector indexes still benefit from metadata like source file and section title."
)

docs = text_splitter.create_documents([sample])
print("Total semantic chunks:", len(docs))
for i, doc in enumerate(docs, 1):
    print(f"--- Chunk {i} ---\n{doc.page_content}")