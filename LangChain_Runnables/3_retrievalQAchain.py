# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 4. python 3_retrievalQAchain.py

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

documents = TextLoader("docs.txt").load()
docs = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)

vectorstore = FAISS.from_documents(docs, GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
retriever = vectorstore.as_retriever()

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="Answer using only the context below.\n\nContext:\n{context}\n\nQuestion: {question}",
)
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)

rag_chain = (
    RunnableParallel(
        context=retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
        question=RunnablePassthrough(),
    ) | prompt | model | StrOutputParser()
)

query = "What are the key takeaways from the document?"
print("Answer:", rag_chain.invoke(query))