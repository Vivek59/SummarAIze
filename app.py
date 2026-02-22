from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, List, Optional

from query_engine import run_query

# -------------------------------------------------
# Create FastAPI app
# -------------------------------------------------
app = FastAPI(
    title="RAG Query API",
    description="Generic RAG system with QA, Extraction, NER, LangGraph",
    version="2.0.0"
)

# -------------------------------------------------
# CORS Middleware (allow all origins for local dev)
# -------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------
# Request Model
# -------------------------------------------------
class QueryRequest(BaseModel):
    question: str

# -------------------------------------------------
# Unified Response Model (CRITICAL FIX)
# -------------------------------------------------
class QueryResponse(BaseModel):
    mode: str
    answer: Optional[str]
    results: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    sources: List[str]

# -------------------------------------------------
# Health Check Endpoint
# -------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok"}

# -------------------------------------------------
# Main Query Endpoint
# -------------------------------------------------
@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    try:
        response = run_query(request.question)

        if not isinstance(response, dict):
            raise ValueError("Query engine returned invalid response")

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
