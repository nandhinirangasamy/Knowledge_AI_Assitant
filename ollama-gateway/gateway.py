
import os
import secrets
import httpx

from fastapi import FastAPI, Header, HTTPException, Request

app = FastAPI(title="Secure Ollama Gateway")

API_KEY = os.environ.get("GATEWAY_API_KEY")
OLLAMA_URL = "http://127.0.0.1:11434"

ALLOWED_PATHS = {
    "generate",
    "chat",
    "embed",
    "embeddings"
}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.api_route(
    "/api/{path:path}",
    methods=["POST"]
)
async def ollama_proxy(
    path: str,
    request: Request,
    x_api_key: str = Header(default="")
):
    if not API_KEY:
        raise HTTPException(500, "Gateway key not configured")

    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "Invalid API key")

    if path not in ALLOWED_PATHS:
        raise HTTPException(403, "Endpoint not allowed")

    body = await request.json()

    try:
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(
                f"{OLLAMA_URL}/api/{path}",
                json=body
            )

            response.raise_for_status()
            return response.json()

    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Ollama service unavailable"
        )
