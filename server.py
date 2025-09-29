# server.py
import os
import re
from typing import Dict, Any, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from openai import OpenAI
from anthropic import Anthropic
import yfinance as yf
from duckduckgo_search import DDGS

# -----------------------------------------------------------------------------
# Chargement env & clients
# -----------------------------------------------------------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MAX_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "800"))

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY in .env")
if not ANTHROPIC_API_KEY:
    raise RuntimeError("Missing ANTHROPIC_API_KEY in .env")

oai = OpenAI(api_key=OPENAI_API_KEY)
claude = Anthropic(api_key=ANTHROPIC_API_KEY)

# -----------------------------------------------------------------------------
# FastAPI + CORS pour app.agno.com
# -----------------------------------------------------------------------------
app = FastAPI(title="Local Multi-Agent Endpoint", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://app.agno.com",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Modèles d'E/S
# -----------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None  # toléré par le Playground si envoyé


class ChatResponse(BaseModel):
    response: str
    steps: List[str] = []


class CreateSessionBody(BaseModel):
    agentId: Optional[str] = None  # le Playground peut envoyer agentId


class PostMessageBody(BaseModel):
    message: str


# -----------------------------------------------------------------------------
# Outils "tools"
# -----------------------------------------------------------------------------
def tool_finance_quote(ticker: str) -> Dict[str, Any]:
    t = yf.Ticker(ticker)
    info = t.info or {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    currency = info.get("currency")
    long_name = info.get("longName") or info.get("shortName") or ticker
    return {
        "ticker": ticker.upper(),
        "name": long_name,
        "price": price,
        "currency": currency,
    }


def tool_web_search(query: str, k: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=k):
            results.append(
                {
                    "title": r.get("title", ""),
                    "href": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
            )
    return results


def plan_with_openai(user_msg: str) -> str:
    prompt = f"""
You're the planner. For the user's message, propose a very short plan and which tools to call.
Available tools:
- finance_quote(TICKER) -> get latest price via yfinance
- web_search(QUERY) -> retrieve 3-5 web results

User message: {user_msg}

Return a JSON with fields: "plan", "tools" (list of objects with "name" and "args").
Keep it compact.
"""
    res = oai.responses.create(model="gpt-4.1-mini", input=prompt)
    return res.output_text


def finalize_with_claude(context: str) -> str:
    msg = claude.messages.create(
        model="claude-3-5-sonnet-latest",
        max_tokens=ANTHROPIC_MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a senior analyst. Using the following context (plan, tools used, raw results), "
                    "write a concise, helpful answer for the user with bullet points when relevant.\n\n"
                    f"{context}"
                ),
            }
        ],
    )
    return msg.content[0].text


# -----------------------------------------------------------------------------
# Endpoints "status" requis par l'UI
# (le Playground ping /v1/playground/status et récupère /v1/playground/agents)
# -----------------------------------------------------------------------------
@app.get("/v1/health")
@app.get("/v1/status")
def status():
    return {"ok": True, "service": "local-multi-agent", "version": "1.0"}


@app.get("/v1/playground/status")
def playground_status():
    return {"ok": True, "service": "local-multi-agent", "version": "1.0", "playground": True}


# -----------------------------------------------------------------------------
# Agents
# -----------------------------------------------------------------------------
AGENT_DEF = {
    "id": "finance-team",
    "name": "Finance Reasoning Agent",
    "description": "Multi-agent system with web search + finance data",
    # le Playground lit ce champ et appellera ce chemin pour chatter
    "endpoints": {"chat": "/v1/chat"},
}

@app.get("/v1/agents")
def list_agents():
    return [AGENT_DEF]

@app.get("/v1/agents/{agent_id}")
def get_agent(agent_id: str):
    if agent_id != AGENT_DEF["id"]:
        raise HTTPException(status_code=404, detail="Agent not found")
    return AGENT_DEF

@app.get("/v1/playground/agents")
def playground_agents():
    return [AGENT_DEF]


# -----------------------------------------------------------------------------
# Sessions (mémoire en RAM)
# -----------------------------------------------------------------------------
SESSIONS: Dict[str, Dict[str, Any]] = {}

@app.get("/v1/playground/sessions")
def list_sessions():
    # Le Playground fait souvent un GET avant d’activer les boutons
    # On renvoie la liste complète
    return list(SESSIONS.values())

@app.get("/v1/playground/sessions/{session_id}")
def get_session(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess

@app.post("/v1/playground/sessions")
def create_session(body: CreateSessionBody | None = None):
    # Crée une session liée à l'agent sélectionné (ou celui par défaut)
    agent_id = (body.agentId if body else None) or AGENT_DEF["id"]
    if agent_id != AGENT_DEF["id"]:
        raise HTTPException(status_code=404, detail="Agent not found")

    sid = str(uuid4())
    session = {
        "id": sid,
        "agent": AGENT_DEF,           # l’UI attend souvent l’objet agent
        "agentId": AGENT_DEF["id"],   # …mais on fournit aussi l’id par sûreté
        "endpoints": {"chat": "/v1/chat"},
        "messages": [],
    }
    SESSIONS[sid] = session
    return session

@app.delete("/v1/playground/sessions/{session_id}")
def delete_session(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]
        return {"ok": True}
    raise HTTPException(status_code=404, detail="Session not found")


# -----------------------------------------------------------------------------
# Chat
# -----------------------------------------------------------------------------
@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    steps: List[str] = []

    # 1) Planner
    plan_json = plan_with_openai(req.message)
    steps.append(f"Plan: {plan_json}")

    # 2) Exécution "naïve" des tools
    tools_used_context = []
    low = plan_json.lower()

    tickers = set(re.findall(r"\b[A-Z]{2,5}\b", req.message))
    if "finance_quote" in low and tickers:
        t = list(tickers)[0]
        q = tool_finance_quote(t)
        tools_used_context.append(f"finance_quote({t}) -> {q}")
        steps.append(f"Ran finance_quote for {t}")

    if ("web_search" in low) or ("search" in low):
        res = tool_web_search(req.message, k=4)
        tools_used_context.append(f"web_search('{req.message}') -> {res}")
        steps.append("Ran web_search")

    # 3) Réponse finale
    ctx = f"User: {req.message}\n\n{steps}\n\nTools raw:\n{tools_used_context}"
    final_text = finalize_with_claude(ctx)

    # 4) (optionnel) on pousse dans la session correspondante si fournie
    if req.session_id and req.session_id in SESSIONS:
        SESSIONS[req.session_id]["messages"].append({"role": "user", "content": req.message})
        SESSIONS[req.session_id]["messages"].append({"role": "assistant", "content": final_text})

    return ChatResponse(response=final_text, steps=steps)


# Route pratique si l’UI choisit de chatter via la session:
@app.post("/v1/playground/sessions/{session_id}/messages", response_model=ChatResponse)
def chat_via_session(session_id: str, body: PostMessageBody):
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")

    # proxy vers /v1/chat mais en enregistrant le session_id
    return chat(ChatRequest(message=body.message, session_id=session_id))
