from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    output_dimensionality=768,
)

vector = embedding.embed_query("Delhi is the capital of India")

print("Vector length:", len(vector))
print("First 5 values:", vector[:5])
