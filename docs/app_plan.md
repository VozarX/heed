# HEED app, first version (row 2.9)

Decided Dec 18, 2026. A local web app that puts a window on what already exists (`Session`, planner, replanner,
Executive, camera perception, faster-whisper). No new robot logic.

**Runs in WSL, opened in the Windows browser** at `http://localhost:8000` (WSL2 forwards localhost). MuJoCo, the models
and the Session stay where they are. A desktop wrapper (pywebview) can come later.

## Features (first version)

| # | Feature | Built from |
| --- | --- | --- |
| 1 | **Command box with an editable transcript.** Typed text, or speech: the transcript lands in the box, editable; auto-send after 2 s unless edited (toggle). | `scripts.listen` / faster-whisper |
| 2 | **Plan view with live status.** The model's `say` sentence, then one row per goal relation (pending, running, met, failed), `order` shown as "after #n". Toggle "approve plan before running" (Run / Cancel buttons). | `Plan`, `Executive` |
| 3 | **"What the LLM saw" per call.** System prompt, scene description, history window, raw reply, repair messages, tokens, latency, cost. Running cost total in the status bar. | `LLMClient.chat` (wrapped) |
| 4 | **Execution log.** Every skill call with its SkillResult: skill, args, status, failure code, visual diff, duration. Replans with the failure text sent to the model. | `SkillResult`, `LLMReplanner` |
| 5 | **Questions as buttons.** A model question ("Did you mean…?") is answered by typing or speaking (Yes/No buttons were tried and removed: most questions are open, and the box already takes the answer). Objects that 1.7.7 left (`LEAVE`) show **Tidy it / Leave it**; "Tidy it" adds the relation to the goal (the person's answer, never the model's). | `Outcome`, naming policy |
| 6 | **Stop.** Stops after the current skill (sim). Later: RealArm stop. | stop flag in the Executive |
| 7 | **Live view.** Overhead camera with the robot's-view overlay (outlines, numbers, jaw lines) next to the third-person view, about 5 fps, while skills run. | `scripts/record_clip.py` (`VerticalClip.look`, `_third`) |

Plus, small and needed for the above: a **status bar** (LLM reachable, speech model loaded, sim running, cost so far) and
**scene controls** (reset with a seed, object set) so a demo can be repeated.

Not in the first version (next): plan-only dry run, settings page (provider, model, thinking, history length), saved
sessions and replay, real-arm panel.

## Files

```
smartarm/app/
    __init__.py
    events.py      # Event dataclass + EventBus (thread-safe queue, fan-out to WebSocket clients)
    hooks.py       # RecordingClient (wraps LLMClient), skill wrapper, stop flag, frame sampler
    server.py      # FastAPI app: /, /ws, /api/say, /api/answer, /api/approve, /api/stop, /api/reset, /api/audio
    static/
        index.html # one page, no framework
        app.js
        app.css
scripts/app.py     # python3 -m scripts.app [--port 8000] [--objects ...] [--provider deepseek|ollama]
tests/test_app.py
```
New dependencies: `fastapi`, `uvicorn` (add to `pyproject.toml` as an `app` extra and to the lock file).
`websockets` is already locked.

## How it fits together

**One worker thread owns the simulator.** MuJoCo, the renderers and `Session.say` all run on it, so nothing touches the
world from two threads. The web server only puts requests on the worker's queue and reads events from the bus.

**Events** (JSON over one WebSocket, `/ws`), each with `type`, `t` (wall time), `turn` (command number):

| type | when | payload |
| --- | --- | --- |
| `status` | on connect, on change | llm, stt, sim, cost_usd |
| `heard` | transcript ready | text, source (typed / voice) |
| `llm_call` | after each model call | kind (plan / repair / replan), messages, reply_text, tokens, latency_s, cost_usd |
| `plan` | plan parsed | say, goal (relations + order), needs_approval |
| `relation` | status change | index, key, state (pending / running / met / failed) |
| `skill` | skill start and end | name, args, state, and at the end the SkillResult as JSON |
| `replan` | replanner called | failures sent, new goal or stop sentence |
| `question` | model asks, or objects left | kind (model / leave), text, options, object ids |
| `frame` | about 5 fps while running, once after each step | overhead and third-person as base64 JPEG |
| `outcome` | command finished | the `Outcome` fields |
| `error` | anything raised | message (keys scrubbed) |

**Hooks** (`hooks.py`), so the core code barely changes:
- `RecordingClient(client, bus)`: same `chat()` as `LLMClient`; after each call it publishes `llm_call` with the
  messages and reply. The planner and the replanner get this instead of the plain client.
- Skill wrapper: the same pattern as `record_clip.py`'s `wrap_skills`. Publishes `skill` start and end, checks the stop
  flag before each skill (raises a `Stopped` BaseException so the Executive's error handling doesn't swallow it), and
  triggers a frame.
- Frame sampler: wraps `arm.wait` like the clip recorder, but publishes a JPEG at most every 0.2 s of sim time, and runs
  the robot's-view `look()` when a skill starts or ends. Move the overlay drawing out of `scripts/record_clip.py` into
  `smartarm/viz.py` so both use it.
- Relation status: published from the skill wrapper (which relation the step belongs to) and from the Executive's
  `holds` checks. If that needs a hook in `executive.py`, add an optional `on_event` callback there, default `None`.

**Approve before running.** `Session.say` gets an optional `approve` callback, called with the plan before the Executive
starts; the worker waits on it (the browser's Run / Cancel). Default: no callback, behaviour unchanged.

**Answers.** `/api/answer` with a model question sends the button text as the next sentence. "Tidy it" on a left object
adds `inside(<object id>, <destination>)` to a new goal and runs it, labelled in the log as the person's decision.

**Voice in the page.** A mic button records in the browser (MediaRecorder, hold to talk), posts the audio to
`/api/audio`, the server converts it to 16 kHz WAV (ffmpeg) and runs the same faster-whisper code as `scripts.listen`.
F9 `tools/hold_to_talk.py` keeps working: the server also watches `audio_in/` and treats new files the same way.

## Page layout

```
+---------------------------------------------------------------------------------+
| HEED   LLM ● deepseek-flash   STT ● loaded   SIM ● seed 2000   $0.012   [STOP]   |
+-------------------------+---------------------------+---------------------------+
| Conversation            | Plan                      | Live view                 |
|  you: tidy the table    |  "Putting the fruit in…"  |  [overhead + overlay]     |
|  HEED: Done.            |  1 inside(apple,bowl)  ✓  |  [third-person]           |
|  [Yes] [No]             |  2 inside(banana,bowl) …  |                           |
|                         |  [Run] [Cancel]           |                           |
|  [ transcript box   ]🎤 | Execution log             |  Scene: seed [2000] [Reset]|
|  [Send] □ approve plan  |  pick(apple) ok 8.7 s     |  objects [hero ▾]         |
+-------------------------+---------------------------+---------------------------+
| LLM calls ▸ (click a row: system prompt, scene, history, raw reply, tokens, cost) |
+---------------------------------------------------------------------------------+
```

## Tests (`tests/test_app.py`, no browser, no real model)
- `StubClient` + the fake-table session from the 2.7 tests: one command produces, in order, `heard`, `llm_call`,
  `plan`, `skill` start/end, `relation`, `outcome`.
- Stop: the flag set during the first skill ends the command after that skill, with a clear outcome.
- Approve: Cancel runs no skill; Run runs the plan.
- A model question produces a `question` event; answering it sends the next turn with the history.
- `RecordingClient` never puts the API key in an event.
- FastAPI `TestClient`: `/api/say` and `/ws` round trip.

## Done when
1. `python3 -m scripts.app` in WSL, `http://localhost:8000` in the Windows browser.
2. Three commands in a row (typed, then by voice): each shows the plan, live status, the log, the LLM calls with cost,
   and the live view; the simulator agrees with the robot's verdict.
3. A model question answered with a button; a left object tidied with "Tidy it".
4. Stop pressed mid-command ends it after the current skill.
5. Tests above pass, along with the existing suite.

## Risks
- **Rendering speed in WSL.** Two renders per frame at 5 fps plus `look()` may slow the sim. If so, lower to 2–3 fps
  or render the third-person view only on request.
- **Browser mic permissions.** `localhost` counts as a secure origin, so MediaRecorder works over plain http there.
- **Long first speech load (about 50 s).** Load faster-whisper in the background at start-up and show it in the status bar.


## Status (built, sandbox-tested; not yet run live)

Files: `smartarm/app/{events,hooks,runtime,server}.py`, `smartarm/app/static/{index.html,app.js,app.css}`, `scripts/app.py`, `smartarm/viz.py`, `tests/test_app.py` (10 tests).

Run (WSL; the browser is on Windows):

    pip install fastapi uvicorn
    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.app
    # open http://localhost:8000 ; add --no-speech to skip loading Whisper, --perception for camera only

Checked without a browser or a real model: the event order for one command, Stop after the running skill, approve/cancel, a model question answered by a button
(history carries over), "Tidy it" without a model call, the key never in events, a crash ends the command not the app, Busy refusal, the web round trip
(page, static files, WebSocket). The real simulator with a scripted model: two fruits to the bowl, simulator agrees, 152 live frames.

Not checked until you run it: how the page looks and feels, the microphone button (browser recording, ffmpeg conversion), hold-to-talk clips arriving in the
box, the live DeepSeek call inside the app, camera-only mode, "Tidy it" on a real left-alone object.
