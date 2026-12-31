# Terminal commands (PowerShell, inside LangChain_VectorStores):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-chroma langchain-google-genai langchain-core python-dotenv
# 4. python chroma_ipl_test.py

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

doc1 = Document(
    page_content=(
        "Virat Kohli is one of the most successful and consistent batsmen in IPL history. "
        "Known for his aggressive batting style and chase mastery."
    ),
    metadata={"team": "Royal Challengers Bengaluru", "role": "batter"},
)
doc2 = Document(
    page_content=(
        "Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians "
        "to five titles. He is known for his calm leadership and timing."
    ),
    metadata={"team": "Mumbai Indians", "role": "batter"},
)
doc3 = Document(
    page_content=(
        "MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple "
        "IPL titles. His finishing skills and wicketkeeping are iconic."
    ),
    metadata={"team": "Chennai Super Kings", "role": "wicketkeeper"},
)
doc4 = Document(
    page_content=(
        "Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. "
        "Playing for Mumbai Indians, he is known for his yorkers and death-over control."
    ),
    metadata={"team": "Mumbai Indians", "role": "bowler"},
)
doc5 = Document(
    page_content=(
        "Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. "
        "Representing Chennai Super Kings, he excels in spin, fielding, and lower-order hitting."
    ),
    metadata={"team": "Chennai Super Kings", "role": "all-rounder"},
)

docs = [doc1, doc2, doc3, doc4, doc5]

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="ipl_players",
    persist_directory="./chroma_ipl_db",
)

# 1. Similarity search
print("--- Similarity Search ---")
matches = vector_store.similarity_search("Who is the best death-over fast bowler?", k=2)
for doc in matches:
    print(doc.metadata, "->", doc.page_content)

# 2. Similarity search with score
print("\n--- Similarity Search With Score ---")
scored = vector_store.similarity_search_with_score("IPL captain with five trophies", k=2)
for doc, score in scored:
    print(f"score={score:.4f} | {doc.metadata} -> {doc.page_content}")

# 3. Metadata filter
print("\n--- Metadata Filter (Mumbai Indians) ---")
mi_docs = vector_store.similarity_search(
    "player strengths",
    k=2,
    filter={"team": "Mumbai Indians"},
)
for doc in mi_docs:
    print(doc.metadata, "->", doc.page_content)

# 4. Update an existing document (requires IDs; add a fresh doc with explicit IDs to test CRUD cleanly)
extra_doc = Document(
    page_content="Hardik Pandya is a seam-bowling all-rounder in T20 cricket.",
    metadata={"team": "Mumbai Indians", "role": "all-rounder"},
)
added_ids = vector_store.add_documents([extra_doc], ids=["player_hardik"])
print("\nAdded IDs:", added_ids)

updated_doc = Document(
    page_content="Hardik Pandya is a pace-bowling all-rounder and captaincy option in T20 cricket.",
    metadata={"team": "Mumbai Indians", "role": "all-rounder"},
)
vector_store.update_document(document_id="player_hardik", document=updated_doc)

# 5. Delete the test record
vector_store.delete(ids=["player_hardik"])
print("Deleted player_hardik. Remaining count:", vector_store._collection.count())
