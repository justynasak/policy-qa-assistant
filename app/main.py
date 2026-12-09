import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import retrieve
from app.llm import ask

INVALID = "Invalid request: 'question' must be a non-empty string of 1-1000 characters."


@asynccontextmanager
async def lifespan(app):
    try:
        retrieve.warm_up()
    except Exception as e:
        print("warm-up failed:", e)
    yield


app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    return JSONResponse(status_code=422, content={"error": INVALID})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(body: AskRequest):
    if not body.question.strip():
        return JSONResponse(status_code=422, content={"error": INVALID})
    try:
        result, debug = ask(body.question)
    except Exception as e:
        print("ask failed:", repr(e))
        return JSONResponse(status_code=500, content={
            "error": "The assistant could not produce an answer (model provider unavailable or too slow)."})
    print("ask:", body.question[:60], "->", debug)
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))