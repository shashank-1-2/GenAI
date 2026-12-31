# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install pypdf
# 4. python 3_directory_loader.py

from langchain_community.document_loaders import DirectoryLoader, TextLoader

loader = DirectoryLoader(
    path=".",
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
)

eager_docs = loader.load()
print("Eager count:", len(eager_docs))

for doc in loader.lazy_load():
    print("Lazy source:", doc.metadata.get("source"), "| chars:", len(doc.page_content))
