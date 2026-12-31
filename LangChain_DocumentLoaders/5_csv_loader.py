# Terminal commands (PowerShell, inside LangChain_outputParsers):
# 1. python -m venv venv
# 2. .\venv\Scripts\Activate.ps1
# 3. pip install langchain-core langchain-google-genai python-dotenv
# 3. pip install pypdf
# 3. pip install beautifulsoup4
# 4. python 5_csv_loader.py

from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="matches.csv", encoding="utf-8")
rows = loader.load()

print("Row count:", len(rows))
for row in rows[:3]:
    print(row.page_content)