# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. pip install langchain-text-splitters langchain-community faiss-cpu
# 5. python 2_pdf_reader.py
# Manual RAG Steps (Load → Split → Embed → Retrieve → Generate)

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

load_dotenv()

loader = TextLoader("docs.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

query = "What are the key takeaways from the documents?"
retrieved_docs = retriever.invoke(query)
context = "\n\n".join(doc.page_content for doc in retrieved_docs)

prompt = PromptTemplate(
    template="Based on the following text answer the following question: {query}\n\n{context}",
    input_variables=["query", "context"],
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2,
)

answer = (prompt | model | StrOutputParser()).invoke({"query": query, "context":context})
print("Answer: ",answer)