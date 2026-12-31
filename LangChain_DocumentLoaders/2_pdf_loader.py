# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install pypdf
# 4. python 2_pdf_loader.py

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("Regulatory & Compliance Document Intelligence RAG Pipeline — Technical Report.pdf")
docs = loader.load()

print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)