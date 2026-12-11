
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import (
    OllamaEmbeddings,
    ChatOllama
)

load_dotenv()

VECTOR_DIR = os.getenv("VECTOR_DIR", "vector_db")

COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "knowledge_base"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

CHAT_MODEL = os.getenv(
    "CHAT_MODEL",
    "qwen2.5:3b"
)

TOP_K = int(os.getenv("TOP_K", "4"))

# Ollama URL: local by default, Cloudflare URL on Render
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

# Gateway authentication
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY")

OLLAMA_CLIENT_KWARGS = (
    {"headers": {"x-api-key": GATEWAY_API_KEY}}
    if GATEWAY_API_KEY
    else {}
)

# Embedding model
embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL,
    client_kwargs=OLLAMA_CLIENT_KWARGS
)

# ChromaDB
vector_store = Chroma(
    collection_name=COLLECTION,
    persist_directory=VECTOR_DIR,
    embedding_function=embeddings
)

# Chat model
llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0,
    base_url=OLLAMA_BASE_URL,
    client_kwargs=OLLAMA_CLIENT_KWARGS
)


def ask_question(question: str) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    matches = vector_store.similarity_search_with_score(
        question,
        k=TOP_K
    )

    if not matches:
        return {
            "answer": (
                "I could not find relevant information "
                "in the uploaded documents."
            ),
            "sources": []
        }

    context_parts = []
    sources = []

    for document, score in matches:

        source = document.metadata.get(
            "source",
            "Unknown file"
        )

        page = document.metadata.get("page")

        page_display = (
            page + 1 if isinstance(page, int) else page
        )

        context_parts.append(
            f"Source: {source}, Page: {page_display}\n"
            f"{document.page_content}"
        )

        sources.append({
            "source": source,
            "page": page_display,
            "distance": float(score)
        })

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
You are a careful Knowledge AI Assistant.

Answer using only the provided context.

If the answer is unavailable, say:
"I could not find that information
in the uploaded documents."

Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources
    }


if __name__ == "__main__":

    print("Knowledge AI Assistant is ready!")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        try:
            result = ask_question(question)

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")

            for source in result["sources"]:
                print(source)

        except Exception as error:
            print(f"Error: {error}")
