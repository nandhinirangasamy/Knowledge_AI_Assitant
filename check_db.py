
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(
    model=os.getenv(
        "EMBEDDING_MODEL",
        "nomic-embed-text"
    )
)

db = Chroma(
    collection_name=os.getenv(
        "CHROMA_COLLECTION",
        "knowledge_base"
    ),
    persist_directory=os.getenv(
        "VECTOR_DIR",
        "vector_db"
    ),
    embedding_function=embeddings
)

print("ChromaDB connected successfully!")

count = db._collection.count()

print("Total indexed chunks:", count)

if count == 0:
    print("No documents found. Run ingestion again.")
else:
    print("Documents are available in ChromaDB.")

results = db.similarity_search(
    "What is the main topic of the uploaded documents?",
    k=3
)

print("\nRetrieved document chunks:")

for i, doc in enumerate(results, start=1):

    print(f"\nChunk {i}")

    print("Source:", doc.metadata.get("source"))

    print("Page:", doc.metadata.get("page"))

    print("Content:", doc.page_content[:300])
