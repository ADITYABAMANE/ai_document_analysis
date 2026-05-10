"""
nlp_pipeline.py
All NLP tasks: summarisation, entity extraction, classification, Q&A, structured export.
Uses OpenAI's chat completions API.
"""
import os, json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client = None

def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in .env")
        _client = OpenAI(api_key=api_key)
    return _client


MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _chat(system: str, user: str, json_mode: bool = False) -> str:
    kwargs = dict(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.2,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = get_client().chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


# ── 1. Summarisation ──────────────────────────────────────────────────────────

def summarise(text: str, style: str = "concise") -> dict:
    """
    Returns: { executive_summary, key_points, one_liner }
    style: "concise" | "detailed" | "bullets"
    """
    system = (
        "You are an expert document analyst. "
        "Return ONLY valid JSON with keys: "
        "'executive_summary' (2-4 sentences), "
        "'key_points' (list of strings, 5-8 items), "
        "'one_liner' (one sentence). "
        "Be precise and information-dense."
    )
    if style == "detailed":
        system = system.replace("2-4 sentences", "4-6 sentences")
    user = f"Summarise the following document:\n\n{text[:10000]}"
    raw = _chat(system, user, json_mode=True)
    return json.loads(raw)


# ── 2. Named-entity extraction ────────────────────────────────────────────────

def extract_entities(text: str) -> dict:
    """
    Returns: { people, organisations, locations, dates, amounts, key_terms }
    """
    system = (
        "Extract named entities from the text. "
        "Return ONLY valid JSON with keys: "
        "'people' (list of names), "
        "'organisations' (list), "
        "'locations' (list), "
        "'dates' (list), "
        "'amounts' (list, include currency/units), "
        "'key_terms' (list of important domain terms, max 10). "
        "Return empty lists if none found."
    )
    raw = _chat(system, text[:8000], json_mode=True)
    return json.loads(raw)


# ── 3. Document classification ────────────────────────────────────────────────

def classify_document(text: str) -> dict:
    """
    Returns: { type, domain, language, tone, complexity, topics }
    """
    system = (
        "Classify this document. Return ONLY valid JSON with: "
        "'type' (e.g. Report, Contract, Article, Email, Manual, Invoice, Research Paper, Other), "
        "'domain' (e.g. Finance, Legal, Technology, Healthcare, HR, Marketing, Other), "
        "'language' (ISO 639-1 code, e.g. en), "
        "'tone' (Formal|Informal|Technical|Persuasive|Neutral), "
        "'complexity' (Low|Medium|High), "
        "'topics' (list of 3-5 main topics as strings)."
    )
    raw = _chat(system, text[:5000], json_mode=True)
    return json.loads(raw)


# ── 4. Action-item / task extraction ─────────────────────────────────────────

def extract_action_items(text: str) -> list[dict]:
    """
    Returns list of { action, owner, deadline, priority }
    """
    system = (
        "Extract all action items, tasks, or to-dos from the text. "
        "Return ONLY valid JSON: an object with key 'items', value is a list. "
        "Each item: { 'action': str, 'owner': str or null, 'deadline': str or null, 'priority': 'High'|'Medium'|'Low' }. "
        "Return empty list if none."
    )
    raw = _chat(system, text[:8000], json_mode=True)
    data = json.loads(raw)
    return data.get("items", data) if isinstance(data, dict) else data


# ── 5. Question Answering ─────────────────────────────────────────────────────

def answer_question(text: str, question: str) -> str:
    system = (
        "You are a precise document Q&A assistant. "
        "Answer the question using ONLY information from the provided document. "
        "If the answer is not in the document, say so explicitly. "
        "Be concise (2-4 sentences max)."
    )
    user = f"Document:\n{text[:10000]}\n\nQuestion: {question}"
    return _chat(system, user)


# ── 6. Structured data extraction ────────────────────────────────────────────

def extract_structured_data(text: str) -> dict:
    """
    Extract tables, lists, and key-value pairs as structured JSON.
    """
    system = (
        "Extract all structured data (tables, lists, key-value pairs) from the document. "
        "Return ONLY valid JSON with: "
        "'tables' (list of { title, headers: [], rows: [[]] }), "
        "'key_values' ({ key: value, ... }), "
        "'lists' (list of { title, items: [] }). "
        "Return empty arrays/objects if not found."
    )
    raw = _chat(system, text[:10000], json_mode=True)
    return json.loads(raw)


# ── 7. Sentiment & risk analysis ─────────────────────────────────────────────

def analyse_sentiment_risk(text: str) -> dict:
    system = (
        "Analyse this document for sentiment and risk signals. "
        "Return ONLY valid JSON with: "
        "'overall_sentiment' (Positive|Negative|Neutral|Mixed), "
        "'sentiment_score' (-1.0 to 1.0), "
        "'risk_signals' (list of { signal: str, severity: High|Medium|Low }), "
        "'opportunities' (list of strings), "
        "'red_flags' (list of strings)."
    )
    raw = _chat(system, text[:8000], json_mode=True)
    return json.loads(raw)
