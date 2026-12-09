
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chatbot.rag import ask_question

app = FastAPI(
    title="Knowledge AI Assistant",
    description="PDF-based RAG chatbot API",
    version="1.0.0"
)


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000
    )


@app.get("/")
def home():
    return {
        "message": "Knowledge AI Assistant API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/chat")
def chat(request: ChatRequest):

    try:
        result = ask_question(request.question)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Chat processing failed. Check server logs."
        )
