"""
main.py - AI-powered Document Analysis System API.
Run: uvicorn backend.main:app --reload --port 8001
"""
import sys, os, json, uuid, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from backend.document_processor import (
    extract_text, chunk_text, word_count, estimate_read_time
)
from backend import nlp_pipeline as nlp

load_dotenv()

MAX_MB   = int(os.getenv("MAX_UPLOAD_MB", 20))
DEMO_KEY = os.getenv("OPENAI_API_KEY", "")

app = FastAPI(
    title="AI Document Analysis API",
    description="Intelligent document processing: summarisation, NER, Q&A, structured data extraction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (use Redis in production)
JOBS: dict[str, dict] = {}


# ── Models ─────────────────────────────────────────────────────────────────────

class QARequest(BaseModel):
    document_text: str
    question: str


class AnalysisRequest(BaseModel):
    document_text: str
    tasks: list[str]  # e.g. ["summarise","entities","classify","actions","sentiment"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _check_size(content: bytes):
    if len(content) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
def root():
    has_key = bool(DEMO_KEY and DEMO_KEY.startswith("sk-"))
    return {"status": "ok", "openai_configured": has_key}


@app.post("/api/upload", tags=["Upload"])
async def upload_document(file: UploadFile = File(...)):
    """Upload a file and extract its text. Returns raw text + metadata."""
    content = await file.read()
    _check_size(content)
    try:
        text = extract_text(content, file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return {
        "filename":      file.filename,
        "size_bytes":    len(content),
        "word_count":    word_count(text),
        "read_time_min": estimate_read_time(text),
        "char_count":    len(text),
        "preview":       text[:500],
        "full_text":     text,
    }


@app.post("/api/analyse", tags=["Analysis"])
async def analyse_document(req: AnalysisRequest):
    """
    Run one or more NLP tasks on provided text.
    tasks: any of summarise | entities | classify | actions | structured | sentiment
    """
    if not DEMO_KEY or not DEMO_KEY.startswith("sk-"):
        raise HTTPException(503, "OPENAI_API_KEY not configured. Add it to your .env file.")

    text   = req.document_text
    result = {}
    errors = {}

    for task in req.tasks:
        try:
            if task == "summarise":
                result["summary"]   = nlp.summarise(text)
            elif task == "entities":
                result["entities"]  = nlp.extract_entities(text)
            elif task == "classify":
                result["classify"]  = nlp.classify_document(text)
            elif task == "actions":
                result["actions"]   = nlp.extract_action_items(text)
            elif task == "structured":
                result["structured"]= nlp.extract_structured_data(text)
            elif task == "sentiment":
                result["sentiment"] = nlp.analyse_sentiment_risk(text)
        except Exception as e:
            errors[task] = str(e)

    return {"results": result, "errors": errors}


@app.post("/api/qa", tags=["Q&A"])
async def question_answer(req: QARequest):
    """Ask a question about a document."""
    if not DEMO_KEY or not DEMO_KEY.startswith("sk-"):
        raise HTTPException(503, "OPENAI_API_KEY not configured.")
    answer = nlp.answer_question(req.document_text, req.question)
    return {"question": req.question, "answer": answer}


@app.post("/api/demo-analyse", tags=["Demo"])
async def demo_analyse():
    """
    Returns pre-computed analysis for demo purposes (no API key needed).
    Uses a sample business report.
    """
    return {
        "results": {
            "summary": {
                "executive_summary": "Q3 2024 showed strong revenue growth of 23% YoY driven by enterprise software sales and expanded APAC operations. Gross margin improved to 68% despite supply chain pressures. Customer acquisition cost decreased 12% while NPS hit an all-time high of 74.",
                "key_points": [
                    "Revenue grew 23% year-over-year to $4.2M in Q3 2024",
                    "Enterprise segment now represents 61% of total revenue",
                    "APAC expansion driving 40% of new customer acquisition",
                    "Gross margin improved from 64% to 68%",
                    "Customer Acquisition Cost reduced by 12% through referral programs",
                    "Net Promoter Score reached all-time high of 74",
                    "Hiring plan: 18 engineers and 6 sales roles in Q4",
                ],
                "one_liner": "Record Q3 performance with 23% revenue growth and margin expansion positions the company for a strong year-end close.",
            },
            "entities": {
                "people":        ["Sarah Chen (CEO)", "Marcus Webb (CFO)", "Priya Nair (VP Sales)"],
                "organisations": ["Apex Corp", "Meridian Partners", "TechVision APAC"],
                "locations":     ["Singapore", "Sydney", "San Francisco"],
                "dates":         ["Q3 2024", "October 15 2024", "December 31 2024"],
                "amounts":       ["$4.2M revenue", "$1.8M ARR", "68% gross margin"],
                "key_terms":     ["ARR", "NPS", "enterprise", "APAC", "CAC", "churn", "pipeline"],
            },
            "classify": {
                "type":       "Report",
                "domain":     "Finance",
                "language":   "en",
                "tone":       "Formal",
                "complexity": "Medium",
                "topics":     ["Revenue Growth", "Enterprise Sales", "APAC Expansion", "Hiring", "Margins"],
            },
            "sentiment": {
                "overall_sentiment": "Positive",
                "sentiment_score":   0.78,
                "risk_signals":      [{"signal": "Supply chain pressures", "severity": "Medium"}],
                "opportunities":     ["APAC market expansion", "Enterprise upsell pipeline", "Referral program scaling"],
                "red_flags":         [],
            },
        },
        "errors": {},
        "is_demo": True,
    }
