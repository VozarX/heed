"""Row 2.9: the web server. A thin layer: it turns requests into jobs for the worker (runtime.py) and streams the bus to the page over one WebSocket."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .runtime import Busy, AppRuntime


def create_app(runtime: AppRuntime, page: str = "static") -> FastAPI:
    """page: the folder with the page: `static` (Dec 19, plain) or `web` (Dec 29, built from webapp/)."""
    here = Path(__file__).parent / page
    app = FastAPI(title="HEED", docs_url=None, redoc_url=None)
    bus = runtime.bus

    def busy(e: Busy):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)

    @app.get("/")
    def index():
        return FileResponse(here / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        return runtime.status()

    @app.post("/api/say")
    async def say(req: Request):
        body = await req.json()
        text = str(body.get("text", "")).strip()
        if not text:
            return JSONResponse({"ok": False, "error": "empty command"}, status_code=400)
        try:
            runtime.say(text, source=str(body.get("source", "typed")), approve=bool(body.get("approve", True)))
        except Busy as e:
            return busy(e)
        return {"ok": True}

    @app.post("/api/approve")
    async def approve(req: Request):
        body = await req.json()
        return {"ok": runtime.approve(bool(body.get("run", False)))}

    @app.post("/api/answer")
    async def answer(req: Request):
        """A button. kind "model": the button text is the next sentence. kind "leave": 'Tidy it' adds the relation (your decision, not the model's)."""
        body = await req.json()
        try:
            if body.get("kind") == "leave":
                if body.get("choice") == "tidy":
                    runtime.answer_tidy(str(body["id"]), str(body["destination"]))
                else:
                    bus.publish("outcome", reply=f"Okay, I will leave the {str(body.get('label') or body.get('id'))} alone.", answered=True)
            else:
                runtime.say(str(body.get("text", "")), source="button", approve=bool(body.get("approve", True)))
        except Busy as e:
            return busy(e)
        return {"ok": True}

    @app.post("/api/views")
    async def views(req: Request):
        runtime.look_at([str(v) for v in (await req.json()).get("views", [])])
        return {"ok": True}

    @app.post("/api/resume")
    def resume():
        try:
            runtime.resume()
        except Busy as e:
            return busy(e)
        return {"ok": True}

    @app.post("/api/home")
    def home():
        try:
            runtime.home()
        except Busy as e:
            return busy(e)
        return {"ok": True}

    @app.post("/api/stop")
    def stop():
        runtime.request_stop()
        return {"ok": True}

    @app.post("/api/reset")
    async def reset(req: Request):
        body = await req.json()
        try:
            runtime.reset(body.get("seed"), body.get("objects"))
        except Busy as e:
            return busy(e)
        return {"ok": True}

    @app.post("/api/audio")
    async def audio(req: Request):
        data = await req.body()
        if len(data) < 200:
            return {"ok": False, "reason": "no audio", "text": ""}
        return await asyncio.get_running_loop().run_in_executor(None, runtime.transcribe_bytes, data, req.headers.get("content-type", ""))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q = bus.subscribe(asyncio.get_running_loop())
        try:
            await sock.send_text(json.dumps({"type": "hello", "events": bus.snapshot(), "status": runtime.status()}))
            while True:
                batch = [await q.get()]
                while not q.empty():
                    batch.append(q.get_nowait())
                # a slow browser must never queue up old frames in front of "stopping"/"outcome": send every other event, and only the newest frame
                frames = [e for e in batch if e["type"] == "frame"]
                for ev in [e for e in batch if e["type"] != "frame"] + frames[-1:]:
                    await sock.send_text(json.dumps(ev))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bus.unsubscribe(q)

    class NoCacheStatic(StaticFiles):          # the page's script and style change while the app is being built: never serve a stale copy
        async def get_response(self, path, scope):
            r = await super().get_response(path, scope)
            r.headers["Cache-Control"] = "no-store"
            return r

    app.mount("/static", NoCacheStatic(directory=here), name="static")
    return app
