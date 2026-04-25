from __future__ import annotations
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..agents.crafting import CraftingAgent
from ..agents.extraction import ExtractionAgent
from ..core.activity import ActivityLog
from ..core.platform import Platform
from ..llm.gemma_mlx import GemmaMLXAdapter
from ..memory.conversation import ConversationMemory
from ..memory.parsed_chat import ParsedChat
from ..memory.persona import PersonaMemory
from ..memory.self_memory import PersonaMode, SelfMemory
from ..storage import SessionStorage
from ..utils.whatsapp import WhatsAppParser


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = REPO_ROOT / "web"
DATA_DIR = REPO_ROOT / "data"


class CreateCharacterBody(BaseModel):
    name: str
    character: str = ""
    backstory: str = ""
    style: str = ""
    humor_style: str = ""


class CraftCharacterBody(BaseModel):
    name: str
    seed: str = ""


class BuildFromChatBody(BaseModel):
    target: str
    user_name_hint: str | None = None


class ChatBody(BaseModel):
    message: str


class SkipBody(BaseModel):
    hours: float = 2.0


def _sse(kind: str, payload: dict) -> str:
    body = json.dumps(payload)
    if kind == "chunk":
        return f"data: {body}\n\n"
    return f"event: {kind}\ndata: {body}\n\n"


def _stream_events(event_iter) -> StreamingResponse:
    def gen():
        for ev in event_iter:
            kind = ev.get("kind", "message")
            if kind == "chunk":
                yield f"data: {json.dumps({'chunk': ev['text']})}\n\n"
            else:
                yield f"event: {kind}\ndata: {json.dumps(ev)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


def create_app(
    session: str = "default",
    model_name: str | None = None,
) -> FastAPI:
    model_name = model_name or os.environ.get(
        "SOUL_MODEL", "mlx-community/gemma-3-4b-it-4bit"
    )
    storage = SessionStorage(DATA_DIR / session)
    llm = GemmaMLXAdapter(model_name=model_name)

    activity = ActivityLog()
    crafting_agent = CraftingAgent(llm, activity=activity)
    extraction_agent = ExtractionAgent(llm, activity=activity)

    state: dict = {"platform": None, "pending_chat": None}

    def _build_platform(persona: PersonaMemory, convo: ConversationMemory) -> Platform:
        return Platform(llm, persona, convo, storage, activity=activity)

    def _install_persona(persona: PersonaMemory) -> PersonaMemory:
        convo = ConversationMemory(persona_id=persona.id)
        storage.save_persona(persona)
        storage.save_conversation(convo)
        state["platform"] = _build_platform(persona, convo)
        return persona

    def _ensure_loaded() -> Platform | None:
        if state["platform"] is not None:
            return state["platform"]
        persona = storage.load_persona()
        if persona is None:
            return None
        convo = storage.load_conversation(persona.id)
        state["platform"] = _build_platform(persona, convo)
        return state["platform"]

    app = FastAPI(title="SoulCompiler")

    # --------- introspection ---------
    @app.get("/api/status")
    def status():
        platform = _ensure_loaded()
        return {
            "has_character": platform is not None,
            "model": model_name,
            "session": session,
        }

    @app.get("/api/persona")
    def get_persona():
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(404, "No character created yet.")
        return json.loads(platform.persona.model_dump_json())

    @app.get("/api/history")
    def get_history():
        platform = _ensure_loaded()
        if platform is None:
            return {"history": []}
        return {"history": [t.model_dump(mode="json") for t in platform.conversation.history]}

    @app.get("/api/presence")
    def get_presence():
        platform = _ensure_loaded()
        if platform is None:
            return {"state": "no_character"}
        snap = platform.presence_snapshot()
        # Let the character decide (in the background) if this is a moment worth
        # texting first. Never blocks the response.
        platform.maybe_proactive(snap)
        return {
            **snap.to_dict(),
            "schedule_today": platform.schedule_today(),
            "character_name": platform.persona.self_mem.name,
            "pending": platform.pending.to_dict() if platform.pending is not None else None,
            "situation": platform.effective_situation(snap),
            "history_length": len(platform.conversation.history),
        }

    @app.post("/api/wake")
    def wake():
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(400, "No character to wake.")
        snap = platform.force_wake()
        return snap.to_dict()

    @app.post("/api/force")
    def force_answer():
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(400, "No character yet.")
        was_pending = platform.force_answer()
        return {"was_pending": was_pending}

    @app.post("/api/skip")
    def skip(body: SkipBody):
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(400, "No character yet.")
        new_now = platform.skip_time(body.hours)
        return {"now": new_now.isoformat(), "offset_hours": (platform._time_offset.total_seconds() / 3600)}

    @app.get("/api/activity")
    def get_activity():
        return {"events": activity.snapshot()}

    # --------- character creation ---------
    @app.post("/api/character")
    def create_character_manual(body: CreateCharacterBody):
        persona = PersonaMemory(
            self_mem=SelfMemory(
                name=body.name.strip() or "Kai",
                character=body.character.strip(),
                style=body.style.strip(),
                humor_style=body.humor_style.strip(),
                backstory=body.backstory.strip(),
                mode=PersonaMode.CRAFTED,
            )
        )
        persona = _install_persona(persona)
        return json.loads(persona.model_dump_json())

    @app.post("/api/character/craft")
    def create_character_crafted(body: CraftCharacterBody):
        if not body.name.strip():
            raise HTTPException(400, "A name is required.")
        self_mem = crafting_agent.run(name=body.name, seed=body.seed)
        persona = PersonaMemory(self_mem=self_mem, mode=PersonaMode.CRAFTED)
        persona = _install_persona(persona)
        return json.loads(persona.model_dump_json())

    @app.post("/api/character/whatsapp/upload")
    async def upload_whatsapp(file: UploadFile = File(...)):
        raw = await file.read()
        text = raw.decode("utf-8", errors="replace")
        parsed = WhatsAppParser.parse_text(text)
        if not parsed.lines:
            raise HTTPException(400, "Couldn't parse any messages. Is this a WhatsApp export?")
        state["pending_chat"] = parsed
        counts = parsed.counts()
        return {
            "total_messages": len(parsed.lines),
            "start": parsed.start.isoformat() if parsed.start else None,
            "end": parsed.end.isoformat() if parsed.end else None,
            "participants": [
                {"name": p, "messages": counts[p]} for p in parsed.participants
            ],
        }

    @app.post("/api/character/whatsapp/build")
    def build_from_whatsapp(body: BuildFromChatBody):
        parsed: ParsedChat | None = state.get("pending_chat")
        if parsed is None:
            raise HTTPException(400, "Upload a chat export first.")
        if body.target not in parsed.participants:
            raise HTTPException(400, f"'{body.target}' is not a participant in the uploaded chat.")
        persona = extraction_agent.run(parsed, body.target, body.user_name_hint)
        persona = _install_persona(persona)
        state["pending_chat"] = None
        return json.loads(persona.model_dump_json())

    # --------- session lifecycle ---------
    @app.post("/api/reset")
    def reset():
        storage.wipe()
        state["platform"] = None
        state["pending_chat"] = None
        return {"ok": True}

    # --------- chat ---------
    @app.post("/api/chat")
    def chat(body: ChatBody):
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(400, "Create a character first.")
        if not body.message.strip():
            raise HTTPException(400, "Empty message.")
        return _stream_events(platform.stream_turn(body.message))

    @app.post("/api/drain")
    def drain():
        platform = _ensure_loaded()
        if platform is None:
            raise HTTPException(400, "No character yet.")
        return _stream_events(platform.drain_stream())

    # --------- static frontend ---------
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def index():
            return FileResponse(WEB_DIR / "index.html")

    return app
