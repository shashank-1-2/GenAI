# Terminal commands (PowerShell, inside LangChain_retrievers):
# 0. python -m venv venv
# 1. .\venv\Scripts\Activate.ps1
# 2. pip install langchain-core langchain-community langchain-chroma langchain-google-genai wikipedia python-dotenv
# 3. python 1_retrievers.py

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.retrievers import WikipediaRetriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2)

# Sample corpus with intentional near-duplicates to demonstrate MMR
docs = [
    Document(
        page_content="Glacier melt rates are accelerating in polar regions due to rising temperatures.",
        metadata={"doc_id": "D1", "topic": "climate"},
    ),
    Document(
        page_content="Polar glaciers are melting rapidly as global average temperatures climb.",
        metadata={"doc_id": "D2", "topic": "climate"},
    ),
    Document(
        page_content="Coastal cities face higher storm surges and erosion from rising sea levels.",
        metadata={"doc_id": "D3", "topic": "climate"},
    ),
    Document(
        page_content="Wildfire frequency has increased in dry regions during prolonged heatwaves.",
        metadata={"doc_id": "D4", "topic": "climate"},
    ),
    Document(
        page_content="LCEL pipes compose prompts, retrievers, models, and parsers into Runnables.",
        metadata={"doc_id": "D5", "topic": "rag"},
    ),
]

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="retriever_demo",
)

# 1. Vector Store Retriever (standard top-k similarity)
similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)
print("=== 1. Vector Store Retriever (similarity) ===")
for d in similarity_retriever.invoke("climate impacts"):
    print(d.metadata, "->", d.page_content)

# 2. MMR Retriever (relevance + diversity)
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 5, "lambda_mult": 0.5},
)
print("\n=== 2. MMR Retriever ===")
for d in mmr_retriever.invoke("climate impacts"):
    print(d.metadata, "->", d.page_content)

# 3. Multi-Query Retriever (LLM-expanded sub-queries + deduplication)
query_gen_prompt = PromptTemplate(
    input_variables=["question"],
    template=(
        "Generate 3 short, distinct search queries for this question, one per line:\n"
        "{question}"
    ),
)
query_gen_chain = query_gen_prompt | llm | StrOutputParser()


def multi_query_retrieve(question: str) -> list[Document]:
    variants = [
        line.strip("-•* 0123456789.")
        for line in query_gen_chain.invoke({"question": question}).splitlines()
        if line.strip()
    ]
    queries = [question] + variants[:3]
    seen: dict[str, Document] = {}
    for q in queries:
        for doc in similarity_retriever.invoke(q):
            seen[doc.page_content] = doc
    return list(seen.values())


multi_query_retriever = RunnableLambda(multi_query_retrieve)
print("\n=== 3. Multi-Query Retriever ===")
for d in multi_query_retriever.invoke("How do we ground LLM answers?"):
    print(d.metadata, "->", d.page_content)

# 4. Contextual Compression (extract only query-relevant sentences)
compress_prompt = PromptTemplate(
    input_variables=["question", "context"],
    template=(
        "Extract ONLY the sentences directly relevant to the question. "
        "If none are relevant, return nothing.\n\n"
        "Question: {question}\n"
        "Text:\n{context}"
    ),
)
compressor_chain = compress_prompt | llm | StrOutputParser()

raw_docs = mmr_retriever.invoke("climate impacts")
compressed = compressor_chain.invoke(
    {
        "question": "What coastal risks exist?",
        "context": "\n".join(d.page_content for d in raw_docs),
    }
)
print("\n=== 4. Contextual Compression ===")
print(compressed)

# 5. Wikipedia Retriever
wiki_retriever = WikipediaRetriever(top_k_results=2, doc_content_chars_max=500)
print("\n=== 5. Wikipedia Retriever ===")
for d in wiki_retriever.invoke("Retrieval-augmented generation"):
    print(d.metadata.get("title"), "->", d.page_content[:180])
