import asyncio
import contextlib
import io

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

# Import both agents
from myfirstagentlongchain import ask as llm_agent
from myfirstragagent import ask as rag_agent


app = FastAPI(title="Multi Agent Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

lock = asyncio.Lock()

# Store chat history
conversations = {}


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


def build_prompt(history, message):

    if not history:
        return message

    lines = []

    for turn in history:
        lines.append(f"User: {turn['user']}")
        lines.append(f"Assistant: {turn['assistant']}")

    lines.append(f"User: {message}")

    return "\n".join(lines)


def choose_agent(message: str):
    """
    Automatically choose which agent should answer.
    """

    text = message.lower()

    rag_keywords = [
        "policy",
        "leave",
        "employee",
        "expense",
        "travel",
        "document",
        "documents",
        "pdf",
        "handbook",
        "manual",
        "guideline",
        "rule",
        "regulation",
        "company",
        "vacation",
        "holiday",
        "knowledge base",
        "hr"
    ]

    if any(keyword in text for keyword in rag_keywords):
        return rag_agent

    return llm_agent


def run_agent(prompt):

    buffer = io.StringIO()

    agent = choose_agent(prompt)

    with contextlib.redirect_stdout(buffer):
        answer = agent(prompt)

    output = buffer.getvalue()

    trace = []

    for line in output.splitlines():

        line = line.strip()

        if not line:
            continue

        trace.append(
            {
                "type": "info",
                "text": line
            }
        )

    return trace, answer


@app.post("/api/chat")
async def chat(req: ChatRequest):

    async with lock:

        try:

            history = conversations.setdefault(req.session_id, [])

            prompt = build_prompt(history, req.message)

            trace, answer = await run_in_threadpool(
                run_agent,
                prompt
            )

            history.append(
                {
                    "user": req.message,
                    "assistant": answer
                }
            )

            return {
                "answer": answer,
                "trace": trace,
                "error": None
            }

        except Exception as e:

            return {
                "answer": "",
                "trace": [],
                "error": str(e)
            }


@app.post("/api/reset")
async def reset(req: ChatRequest):

    conversations.pop(req.session_id, None)

    return {
        "ok": True
    }


app.mount(
    "/",
    StaticFiles(directory=".", html=True),
    name="static"
)