
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chatbot.rag import ask_question


# -----------------------------------
# LOGGING CONFIGURATION
# -----------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# -----------------------------------
# FASTAPI APPLICATION
# -----------------------------------

app = FastAPI(
    title="Knowledge AI Assistant",
    description="PDF-based RAG chatbot API",
    version="1.0.0"
)


# -----------------------------------
# REQUEST MODEL
# -----------------------------------

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=4000,
        description="User question about uploaded PDF documents"
    )


# -----------------------------------
# HOME ENDPOINT
# -----------------------------------

@app.get("/")
def home():

    return {
        "message": "Knowledge AI Assistant API is running",
        "status": "success"
    }


# -----------------------------------
# HEALTH CHECK
# -----------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "Knowledge AI Assistant"
    }


# -----------------------------------
# CHAT ENDPOINT
# -----------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    logger.info("Received chat request")

    try:

        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        logger.info("Processing user question")

        # Execute RAG pipeline
        result = ask_question(question)

        logger.info("RAG processing completed successfully")

        return result

    except HTTPException:
        raise

    except ValueError as error:

        logger.exception("Invalid value during chat processing")

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        # Print full traceback in Render Application Logs
        logger.exception(
            "Chat processing failed: %s",
            str(error)
        )

        raise HTTPException(
            status_code=500,
            detail="Chat processing failed. Check Render application logs."
        )
