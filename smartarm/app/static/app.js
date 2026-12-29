"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

let ws, sendTimer = null, relRows = {}, logRows = [], callCount = 0, selCall = null, busy = false, awaitingApproval = false;
const calls = [];

// ---- connection --------------------------------------------------------------------------------------------------
function connect() {
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "hello") { resetPanels(); ev.events.forEach(handle); if (ev.status) setStatus(ev.status); return; }
    handle(ev);
  };
  ws.onclose = () => { dot("chip-sim", "bad"); setTimeout(connect, 1500); };
}

function resetPanels() {
  $("chat").innerHTML = ""; $("log").innerHTML = ""; $("plan").innerHTML = '<div class="muted">No command yet.</div>';
  $("calls").querySelector("tbody").innerHTML = ""; calls.length = 0; callCount = 0; relRows = {}; logRows = [];
}

// ---- helpers -----------------------------------------------------------------------------------------------------
function dot(chip, cls, title) { const d = $(chip).querySelector(".dot"); d.className = "dot " + (cls || ""); if (title !== undefined) $(chip).title = title; }
function say(who, text, small) {
  const m = el("div", "msg " + who, text);
  if (small) m.appendChild(el("small", "", small));
  $("chat").appendChild(m); $("chat").scrollTop = $("chat").scrollHeight; return m;
}
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  let j = {}; try { j = await r.json(); } catch (e) {}
  if (!r.ok) say("err", j.error ? "Not now: " + j.error : "Request failed (" + r.status + ")");
  return j;
}
let state = {};
function setStatus(part) {
  // status events come from two places (the worker: busy/sim/stt/info; the LLM client: llm/cost), so merge them, never replace
  state = Object.assign(state, part); const s = state;
  busy = !!s.busy;
  if (s.llm) { dot("chip-llm", s.llm.ok === true ? "ok" : s.llm.ok === false ? "bad" : "", s.llm.provider + " " + s.llm.model);
    $("chip-llm").lastChild.textContent = "LLM " + s.llm.model; }
  const stt = s.stt; dot("chip-stt", stt === "loaded" ? "ok" : stt === "loading" ? "run" : "bad", "speech model: " + stt);
  $("chip-stt").lastChild.textContent = "speech " + stt;
  dot("chip-sim", s.error ? "bad" : s.sim === "ready" ? (busy ? "run" : "ok") : "run", s.error || "");
  const i = s.info || {}; $("chip-sim").lastChild.textContent = "simulator" + (i.mode ? " · " + i.mode : "") + (i.seed !== undefined ? " · seed " + i.seed : "");
  if (s.cost_usd !== undefined) $("chip-cost").textContent = "$" + s.cost_usd.toFixed(4) + " · " + (s.llm_calls || 0) + " calls";
  $("send").disabled = busy;
}

// ---- events ------------------------------------------------------------------------------------------------------
function handle(ev) {
  switch (ev.type) {
    case "status": setStatus(ev); break;
    case "heard": {
      $("plan").innerHTML = '<div class="muted">Thinking…</div>'; $("log").innerHTML = ""; relRows = {}; logRows = []; $("approvebar").hidden = true;
      say("you", ev.text, ev.source === "typed" ? "" : ev.source); break; }
    case "plan": renderPlan(ev); break;
    case "relation": setRel(ev.key, ev.state); break;
    case "skill": logSkill(ev); break;
    case "replan": logReplan(ev); break;
    case "look": note("👁", "looked: " + (ev.names.length ? ev.names.map((n) => n.replaceAll("_", " ")).join(", ") : "nothing on the table") + (ev.find_s ? "  (" + (ev.find_s + ev.trace_s).toFixed(1) + " s)" : "")); break;
    case "grip": note("✊", "grip " + ev.attempt + " on " + ev.object.replaceAll("_", " ") + ": " + ev.width_mm + " mm wide"); break;
    case "grip_check": ev.tries.forEach((t, i) => note(t.held ? "✓" : "✗", "try " + (i + 1) + ": " + (t.held ? "holding it, fingers " + t.gap_mm + " mm apart" : t.gap_mm < 1.2 ? "the fingers closed on nothing" : "not holding it"))); break;
    case "llm_call": addCall(ev); break;
    case "question": addQuestion(ev); break;
    case "transcript": onTranscript(ev); break;
    case "outcome": onOutcome(ev); break;
    case "frame": $("img-over").src = "data:image/jpeg;base64," + ev.overhead; $("img-third").src = "data:image/jpeg;base64," + ev.third; break;
    case "scene": $("scene").textContent = ev.text; break;
    case "error": say("err", (ev.where ? ev.where + ": " : "") + ev.message); break;
    case "stopping": say("heed", "Stopping…"); break;
  }
}

function renderPlan(ev) {
  const p = $("plan"); p.innerHTML = "";
  const head = el("div", "say", ev.say || ""); if (ev.by === "you") head.textContent += "  (your decision)"; p.appendChild(head);
  if (ev.say && !ev.replan && ev.by !== "you") say("heed", ev.say);
  relRows = {};
  ev.relations.forEach((r) => {
    const row = el("div", "rel pending"); row.appendChild(el("span", "st", "○")); row.appendChild(el("span", "", (r.index + 1) + "  " + r.key));
    if (r.after.length) row.appendChild(el("span", "after", "after #" + r.after.map((a) => a + 1).join(", #")));
    p.appendChild(row); relRows[r.key] = row;
  });
  if (ev.hints && Object.keys(ev.hints).length) p.appendChild(el("div", "cap", "hints: " + Object.entries(ev.hints).map(([k, v]) => k + " (" + v.join(", ") + ")").join(", ")));
  awaitingApproval = !!ev.needs_approval; $("approvebar").hidden = !awaitingApproval;
}
const ICON = { pending: "○", running: "◔", met: "✓", failed: "✗" };
function setRel(key, state) {
  const row = relRows[key]; if (!row) return;
  row.className = "rel " + state; row.querySelector(".st").textContent = ICON[state] || "○";
  if (state !== "pending") { awaitingApproval = false; $("approvebar").hidden = true; }
}
function logSkill(ev) {
  const label = ev.name + "(" + Object.values(ev.args || {}).join(", ") + ")";
  if (ev.state === "start") {
    const row = el("div", "logrow"); const head = el("div", "head"); head.appendChild(el("span", "run", "…")); head.appendChild(el("span", "", label));
    row.appendChild(head); row.appendChild(el("div", "detail")); row.onclick = () => row.classList.toggle("open");
    $("log").appendChild(row); logRows.push({ label, row }); $("log").scrollTop = $("log").scrollHeight; return;
  }
  const r = [...logRows].reverse().find((x) => x.label === label && x.row.querySelector(".run")) || null; if (!r) return;
  if (ev.state === "stopped") { const h = r.row.querySelector(".head"); h.innerHTML = ""; h.appendChild(el("span", "bad", "■")); h.appendChild(el("span", "", label)); h.appendChild(el("span", "muted", "stopped while moving")); return; }
  const res = ev.result, ok = res.status === "success", head = r.row.querySelector(".head"); head.innerHTML = "";
  head.appendChild(el("span", ok ? "ok" : "bad", ok ? "✓" : "✗")); head.appendChild(el("span", "", label));
  head.appendChild(el("span", "muted", (ok ? "" : res.failure_code + " · ") + (res.visual_diff || "") + (res.duration ? " · " + res.duration + " s" : "")));
  r.row.querySelector(".detail").textContent = JSON.stringify(res, null, 1);
}
function note(icon, text) {
  const row = el("div", "logrow note"), head = el("div", "head"); head.appendChild(el("span", "muted", icon)); head.appendChild(el("span", "muted", text));
  row.appendChild(head); $("log").appendChild(row); $("log").scrollTop = $("log").scrollHeight;
}
function logReplan(ev) {
  const row = el("div", "logrow replan");
  row.textContent = ev.stage === "asking" ? "↻ asking the model again after: " + ev.failures.join(" | ")
    : (ev.goal ? "↻ new plan from the model" : "↻ the model has nothing more to try");
  $("log").appendChild(row); $("log").scrollTop = $("log").scrollHeight;
}
function addCall(ev) {
  callCount++; calls.push(ev);
  const tr = el("tr"); [callCount, ev.turn, ev.kind, ev.model || "", ev.error ? "error" : ev.tokens, ev.latency_s, "$" + (ev.cost_usd || 0).toFixed(5)].forEach((v) => tr.appendChild(el("td", "", String(v))));
  const idx = calls.length - 1; tr.onclick = () => showCall(idx, tr);
  $("calls").querySelector("tbody").appendChild(tr);
  $("calls-note").textContent = "· " + callCount + " calls, total $" + (ev.total_cost_usd || 0).toFixed(4);
}
function showCall(i, tr) {
  if (selCall) selCall.classList.remove("sel"); selCall = tr; tr.classList.add("sel");
  const ev = calls[i], d = $("call-detail"); d.innerHTML = "";
  d.appendChild(el("div", "muted", ev.kind + " · " + (ev.prompt_tokens || 0) + " in + " + (ev.completion_tokens || 0) + " out tokens · " + ev.latency_s + " s · $" + (ev.cost_usd || 0).toFixed(5)));
  (ev.messages || []).forEach((m) => { d.appendChild(el("div", "role", m.role)); d.appendChild(el("pre", "", m.content)); });
  d.appendChild(el("div", "role", ev.error ? "error" : "reply")); d.appendChild(el("pre", "", ev.error || ev.reply_text));
}
function addQuestion(ev) {
  const box = el("div", "q");
  if (ev.kind === "leave") {
    box.appendChild(el("span", "muted", ev.text));
    (ev.objects || []).forEach((o) => {
      box.appendChild(el("span", "", o.label + " → " + o.destination));
      const t = el("button", "primary", "Tidy it"); t.onclick = () => { box.remove(); post("/api/answer", { kind: "leave", choice: "tidy", id: o.id, destination: o.destination }); };
      const l = el("button", "", "Leave it"); l.onclick = () => { box.remove(); post("/api/answer", { kind: "leave", choice: "leave", id: o.id, label: o.label }); };
      box.appendChild(t); box.appendChild(l);
    });
  } else {
    (ev.options || []).forEach((o) => { const b = el("button", "", o); b.onclick = () => { box.remove(); post("/api/answer", { kind: "model", text: o, approve: $("approve").checked }); }; box.appendChild(b); });
  }
  if (box.children.length) { $("chat").appendChild(box); $("chat").scrollTop = $("chat").scrollHeight; }
}
function onOutcome(ev) {
  let note = [];
  if (ev.goal !== undefined && ev.goal !== null) {
    note.push(ev.done ? "done" : "not done"); note.push(ev.steps + " steps"); if (ev.replans) note.push(ev.replans + " replan(s)");
    note.push(Math.round(ev.seconds) + " s"); note.push("$" + (ev.cost_usd || 0).toFixed(4));
    if (ev.truth) note.push("simulator: " + Object.entries(ev.truth).map(([k, v]) => k + " " + (v ? "yes" : "NO")).join(", "));
  }
  say(ev.error ? "err" : "heed", ev.reply, note.join(" · "));
  $("approvebar").hidden = true; awaitingApproval = false;
  // a relation that never ran (stopped, cancelled) should not stay "pending" forever
}
function onTranscript(ev) {
  if (!ev.ok) { say("heed", "I did not hear anything usable (" + ev.reason + ").", ev.source); return; }
  $("box").value = ev.text; $("box").focus();
  clearTimeout(sendTimer);
  if ($("autosend").checked && !busy) sendTimer = setTimeout(send, 2000);
}

// ---- actions -----------------------------------------------------------------------------------------------------
function send() {
  clearTimeout(sendTimer);
  const text = $("box").value.trim(); if (!text) return;
  post("/api/say", { text, approve: $("approve").checked, source: lastSource }).then((j) => { if (j.ok) { $("box").value = ""; lastSource = "typed"; } });
}
let lastSource = "typed";
$("box").addEventListener("input", () => { clearTimeout(sendTimer); lastSource = "typed"; });         // editing the transcript cancels the auto-send
$("box").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("send").onclick = send;
$("stop").onclick = () => { $("stop").textContent = "STOPPING…"; post("/api/stop").then(() => setTimeout(() => { $("stop").textContent = "STOP"; }, 1500)); };
$("run").onclick = () => { $("approvebar").hidden = true; post("/api/approve", { run: true }); };
$("cancel").onclick = () => { $("approvebar").hidden = true; post("/api/approve", { run: false }); };
$("reset").onclick = () => post("/api/reset", { seed: parseInt($("seed").value, 10), objects: $("objects").value.trim() || "hero" });

// hold to talk
let rec = null, chunks = [], stream = null;
async function startRec() {
  if (rec) return;
  try { stream = stream || await navigator.mediaDevices.getUserMedia({ audio: true }); } catch (e) { say("err", "The browser did not give access to the microphone."); return; }
  chunks = []; rec = new MediaRecorder(stream); rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = async () => {
    const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" }); rec = null; $("mic").classList.remove("rec");
    const r = await fetch("/api/audio", { method: "POST", headers: { "Content-Type": blob.type }, body: blob }); const j = await r.json();
    if (j.ok) lastSource = "voice";
  };
  rec.start(); $("mic").classList.add("rec");
}
function stopRec() { if (rec && rec.state === "recording") setTimeout(() => rec && rec.state === "recording" && rec.stop(), 250); }
$("mic").addEventListener("pointerdown", (e) => { e.preventDefault(); startRec(); });
["pointerup", "pointerleave", "pointercancel"].forEach((n) => $("mic").addEventListener(n, stopRec));

connect();
