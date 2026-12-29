import psycopg
import requests
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from db import get_stats, list_documents, log_query, recent_queries
from rag import NoDocumentsError, ask

app = FastAPI(title="HR Policy Assistant")


class AskIn(BaseModel):
    question: str = Field(min_length=3)


@app.get("/")
def home():
    return {"message": "HR Policy Assistant is running"}


@app.get("/documents")
def documents():
    try:
        return list_documents()
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="Database is not available")


@app.post("/ask")
def ask_question(body: AskIn):
    try:
        result = ask(body.question)
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="LLM service (Ollama) is not running")
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="Database is not available")
    except NoDocumentsError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # A logging problem must never break the answer the user is waiting for.
    try:
        log_query(result)
    except psycopg.Error as e:
        print(f"warning: could not log query: {e}")
    return result


@app.get("/stats")
def stats():
    try:
        return get_stats()
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="Database is not available")


@app.get("/queries")
def queries(limit: int = Query(default=10, ge=1, le=100)):
    try:
        return recent_queries(limit)
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="Database is not available")
