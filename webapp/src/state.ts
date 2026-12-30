// What the page shows, worked out from the events of the server (smartarm/app/runtime.py). Pure functions: easy to follow and to replay.
export type Point = [number, number];
export type Thing = { id: string; outline: Point[] };
export type Container = { id: string; x0: number; y0: number; x1: number; y1: number };
export type StepState = "waiting" | "running" | "met" | "failed";
export type Relation = { key: string; rel: string; obj: string; to: string; objs: string[]; state: StepState };
export type Call = { n: number; turn: number; kind: string; model: string; tokens: number; latency: number; cost: number; error?: string; messages: { role: string; content: string }[]; reply: string };
export type Entry = { t: number; text: string; tone: "plain" | "good" | "bad"; detail?: string };
export type Check = { id: string; state: "ok" | "bad" | "now" | "wait"; text: string };
export type Box = "talk" | "look" | "goal" | "yes" | "next" | "grip" | "room" | "move" | "fingers" | "gone" | "others" | "verdict" | "again" | "replan" | "done";
export type Stage = "hear" | "execute" | "evaluate" | "decide";
export type Phase = "starting" | "idle" | "thinking" | "asking" | "running" | "stopping" | "stopped";
type Ev = Record<string, any> & { type: string; t: number; turn: number };

export const STAGE: Record<Box, Stage> = { talk: "hear", look: "hear", goal: "hear", yes: "hear", next: "execute", grip: "execute", room: "execute", move: "execute",
  fingers: "evaluate", gone: "evaluate", others: "evaluate", verdict: "decide", again: "decide", replan: "decide", done: "decide" };

export type State = {
  connected: boolean; phase: Phase; busy: boolean; problem: string;
  status: { sim: string; stt: string; llm: string; llmOk: boolean | null; cost: number; calls: number; info: Record<string, any> };
  frames: { top?: string; wrist?: string; three?: string };
  size: Point; things: Thing[]; containers: Container[]; region: [number, number, number, number] | null; covered: boolean;
  fingers: [Point, Point] | null; active: string;
  sentence: string; say: string; relations: Relation[];
  box: Box; passed: Box[]; checks: Check[]; title: string;
  reply: { text: string; tone: "plain" | "good" | "bad" | "ask" } | null; leftovers: { id: string; label: string; destination: string }[];
  transcript: { text: string; n: number } | null;
  log: Entry[]; calls: Call[]; began: number;
};

export const empty: State = {
  connected: false, phase: "starting", busy: false, problem: "",
  status: { sim: "starting", stt: "off", llm: "", llmOk: null, cost: 0, calls: 0, info: {} },
  frames: {}, size: [1280, 960], things: [], containers: [], region: null, covered: false, fingers: null, active: "",
  sentence: "", say: "", relations: [], box: "talk", passed: [], checks: [], title: "", reply: null, leftovers: [], transcript: null, log: [], calls: [], began: 0,
};

export const plain = (id: string) => id.replaceAll("_", " ");
const big = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);
const list = (xs: string[]) => (xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs.at(-1));

export function relationText(r: Relation): string {
  const o = plain(r.obj), to = plain(r.to);
  if (r.rel === "inside") return big(`${o} into the ${to}`);
  if (r.rel === "on") return big(`${o} onto the ${to}`);
  if (r.rel === "in_region") return r.to.startsWith("where_") ? big(`${o} back where it was`) : big(`${o} to the ${to}`);
  if (r.rel === "aligned") return `Line up ${list(r.objs.map(plain))}`;
  return big(`${o || r.key}`);
}

function at(s: State, box: Box): State {
  if (box === s.box) return s;
  const passed = s.passed.includes(s.box) ? s.passed : [...s.passed, s.box];
  return { ...s, box, passed: passed.filter((b) => b !== box) };
}
/** A new step begins: what was gripped and checked for the last one is no longer lit. */
const freshStep = (s: State): State => ({ ...s, passed: s.passed.filter((b) => STAGE[b] === "hear"), checks: [], fingers: null });
const add = (s: State, ev: Ev, text: string, tone: Entry["tone"] = "plain", detail?: string): State => ({ ...s, log: [...s.log, { t: ev.t, text, tone, detail }].slice(-400) });
function check(s: State, id: string, state: Check["state"], text: string): State {
  const c = { id, state, text };
  return { ...s, checks: s.checks.some((k) => k.id === id) ? s.checks.map((k) => (k.id === id ? c : k)) : [...s.checks, c] };
}

/** The part of the picture where things are, with some room around it. */
function region(things: Thing[], containers: Container[]): State["region"] {
  const xs = [...things.flatMap((t) => t.outline.map((p) => p[0])), ...containers.flatMap((c) => [c.x0, c.x1])];
  const ys = [...things.flatMap((t) => t.outline.map((p) => p[1])), ...containers.flatMap((c) => [c.y0, c.y1])];
  return xs.length ? [Math.min(...xs) - 70, Math.min(...ys) - 80, Math.max(...xs) + 70, Math.max(...ys) + 80] : null;
}

export function reduce(s: State, ev: Ev): State {
  switch (ev.type) {
    case "status": {
      const st = { ...s.status };
      if (ev.sim !== undefined) st.sim = ev.sim;
      if (ev.stt !== undefined) st.stt = ev.stt;
      if (ev.info) st.info = ev.info;
      if (ev.llm) { st.llm = ev.llm.model; st.llmOk = ev.llm.ok; }
      if (ev.cost_usd !== undefined) st.cost = ev.cost_usd;
      if (ev.llm_calls !== undefined) st.calls = ev.llm_calls;
      const busy = ev.busy ?? s.busy;
      let phase = s.phase;
      if (phase === "starting" && st.sim === "ready") phase = "idle";
      if (ev.busy === false && (phase === "running" || phase === "thinking" || phase === "asking" || phase === "stopping")) phase = "idle";
      return { ...s, status: st, busy, phase, problem: ev.error ?? s.problem };
    }
    case "heard":
      return add({ ...s, phase: "thinking", sentence: ev.text, say: "", relations: [], reply: null, leftovers: [], checks: [], fingers: null, active: "", box: "look", passed: ["talk"], title: "", began: ev.t }, ev, `You: ${ev.text}`);
    case "look": {
      const things = ev.things as Thing[], containers = ev.containers as Container[];
      let n: State = { ...s, things, containers, size: ev.size ?? s.size, covered: false, region: s.region && s.phase === "running" ? s.region : region(things, containers) };
      if (s.phase === "thinking") n = at(n, "goal");
      const secs = ev.find_s ? ` (${(ev.find_s + ev.trace_s).toFixed(1)} s)` : "";
      return add(n, ev, `Looked${secs}: ${things.length ? things.map((t) => plain(t.id)).join(", ") : "nothing on the table"}`);
    }
    case "plan": {
      const items: any[] = ev.goal?.goal ?? [];
      const relations: Relation[] = ev.relations.map((r: any, i: number) => ({ key: r.key, rel: items[i]?.rel ?? "", obj: items[i]?.obj ?? "", to: items[i]?.to ?? items[i]?.region ?? "", objs: items[i]?.objs ?? [], state: "waiting" }));
      const n: State = { ...s, relations, say: ev.replan ? s.say : ev.say || s.say, phase: ev.needs_approval ? "asking" : "running", reply: null };
      return add(at(n, ev.needs_approval ? "yes" : "next"), ev, `${ev.replan ? "New plan" : "Plan"}: ${relations.map(relationText).join("; ")}`);
    }
    case "relation": {
      const relations = s.relations.map((r) => (r.key === ev.key ? { ...r, state: ev.state } : r));
      const r = relations.find((x) => x.key === ev.key);
      let n: State = { ...s, relations };
      if (ev.state === "running") n = at({ ...freshStep({ ...n, phase: "running" }), active: r?.obj ?? "", title: r ? relationText(r) : "" }, "next");
      else if (s.phase === "running") {
        n = at(n, "again");
        if (ev.note !== "already true" && r) n = add(n, ev, `${relationText(r)}: ${ev.state === "met" ? "done" : "did not work"}`, ev.state === "met" ? "good" : "bad");
      }
      return n;
    }
    case "step": {
      const box = ev.box as Box;
      let n = at(s, box);
      if (box === "grip") n = { ...freshStep(n), box, active: ev.object ?? s.active, title: `Picking the ${plain(ev.object ?? s.active)}`, checks: [{ id: "grip", state: "now", text: "Looking for a place to grip" }] };
      if (box === "room") n = { ...n, checks: [{ id: "grip", state: "bad", text: "Its neighbours leave no room for the fingers" }, { id: "room", state: "now", text: "Moving a neighbour aside" }], title: `Making room around the ${plain(ev.object ?? s.active)}` };
      if (box === "move") n = { ...n, covered: true };
      if (ev.placing) n = check({ ...n, title: `I am holding the ${plain(s.active)}`, fingers: null }, "place", "now", "Putting it in its place");
      if (box === "fingers") n = check({ ...n, checks: n.checks.filter((c) => c.id !== "down"), title: `Am I really holding the ${plain(s.active)}?`, fingers: null }, "fingers", ev.gap_mm < 1.2 ? "bad" : "ok", ev.gap_mm < 1.2 ? "The fingers closed on nothing" : `Fingers stopped ${Math.round(ev.gap_mm)} mm apart`);
      if (box === "gone") n = check(n, "gone", "now", "Looking if it has left its place");
      return n;
    }
    case "grip": {
      let n: State = { ...s, fingers: ev.fingers ?? null, active: ev.object, title: `Picking the ${plain(ev.object)}` };
      if (ev.attempt > 1) n = { ...n, checks: [{ id: "missed", state: "bad", text: ev.attempt === 2 ? "The first grip missed" : `${ev.attempt - 1} grips missed` }] };
      n = check(n, "grip", "ok", `Free place to grip, ${ev.width_mm} mm wide`);
      return add(check(n, "down", "now", "Going down with open fingers"), ev, `Grip ${ev.attempt} on the ${plain(ev.object)}, ${ev.width_mm} mm wide`);
    }
    case "grip_check": {
      const last = ev.tries.at(-1), o = plain(ev.object);
      let n = check(s, "gone", last.held ? "ok" : "bad", last.held ? (last.still_there === null ? "The width fits, I look again after putting it down" : "It has left its place") : "It is still there, or it slipped");
      n = { ...n, title: last.held ? `Yes, I am holding the ${o}` : `I could not pick up the ${o}` };
      return add(n, ev, last.held ? `Holding the ${o}, fingers ${last.gap_mm} mm apart` : `Not holding the ${o} after ${ev.tries.length} ${ev.tries.length === 1 ? "try" : "tries"}`, last.held ? "good" : "bad");
    }
    case "skill": {
      if (ev.state !== "end") return s;
      const r = ev.result, ok = r.status === "success";
      if (ev.name === "recover" && ok) return s;                    // only the arm going back to rest
      let n: State = s;
      if (ev.name.startsWith("place")) n = { ...check(s, "place", ok ? "ok" : "bad", ok ? "It is where it should be" : r.visual_diff || "It is not where it should be"), title: ok ? "That worked" : "That did not work" };
      if (ev.name === "make_room") n = check(s, "room", ok ? "ok" : "bad", ok ? big(r.visual_diff || "made room") : "Could not make room");
      if (ev.name !== "recover") n = at(n, "verdict");
      const name = `${ev.name.replaceAll("_", " ")}(${Object.values(ev.args ?? {}).map((v: any) => (v?.objs ? `place ${v.index + 1} of a row of ${v.objs.length}` : String(v).startsWith("where_") ? "back where it was" : plain(String(v)))).join(", ")})`;
      return add(n, ev, `${name}: ${ok ? "worked" : r.failure_code}${r.visual_diff ? ". " + big(plain(r.visual_diff)) : ""}`, ok ? "plain" : "bad", JSON.stringify(r, null, 1));
    }
    case "replan":
      return ev.stage === "asking"
        ? add({ ...at(s, "replan"), title: "Stuck: asking DeepSeek for a new plan" }, ev, `Asked for a new plan after: ${ev.failures.join(" | ")}`, "bad")
        : add(ev.goal ? at(s, "next") : s, ev, ev.goal ? "Got a new plan" : "DeepSeek has nothing more to try");
    case "llm_call":
      return { ...s, calls: [...s.calls, { n: s.calls.length + 1, turn: ev.turn, kind: ev.kind, model: ev.model ?? "", tokens: ev.tokens ?? 0, latency: ev.latency_s ?? 0, cost: ev.cost_usd ?? 0, error: ev.error, messages: ev.messages ?? [], reply: ev.reply_text ?? "" }] };
    case "question":
      return ev.kind === "leave" ? { ...s, leftovers: ev.objects ?? [] } : { ...s, reply: { text: ev.text, tone: "ask" } };
    case "transcript":
      return ev.ok ? { ...s, transcript: { text: ev.text, n: ev.t } } : { ...s, reply: { text: `I did not catch that (${ev.reason}).`, tone: "bad" } };
    case "stopping":
      return add({ ...s, phase: "stopping" }, ev, "You pressed stop", "bad");
    case "outcome": {
      if (ev.reset || ev.answered) return { ...s, relations: [], sentence: "", checks: [], active: "", fingers: null, box: "talk", passed: [], reply: { text: ev.reply, tone: "plain" }, phase: "idle" };
      const base: State = { ...s, active: "", fingers: null, covered: ev.stopped ? s.covered : false, checks: ev.stopped ? s.checks : [], title: "" };
      if (ev.stopped) return add({ ...base, phase: "stopped", reply: null }, ev, "Stopped", "bad");
      const asks = !!ev.question, tone = ev.error ? "bad" : asks ? "ask" : ev.done ? "good" : ev.goal ? "bad" : "plain";
      const n = { ...base, phase: "idle" as Phase, relations: ev.cancelled ? [] : s.relations, reply: { text: ev.reply, tone } as State["reply"] };
      return add(at(n, asks || !ev.goal ? "talk" : "done"), ev, `HEED: ${ev.reply}`, tone === "good" ? "good" : tone === "bad" ? "bad" : "plain");
    }
    case "moving":
      return add({ ...s, phase: "thinking", title: ev.text, reply: null, checks: [], fingers: null }, ev, ev.text);
    case "rested":
      return { ...s, phase: "idle", title: "", relations: [], sentence: "", checks: [], covered: false, box: "talk", passed: [], reply: { text: "The plan is dropped. The arm is at rest.", tone: "plain" } };
    case "frame":
      return { ...s, frames: { ...s.frames, ...Object.fromEntries(["top", "wrist", "three"].filter((k) => ev[k]).map((k) => [k, "data:image/jpeg;base64," + ev[k]])) } };
    case "error":
      return add({ ...s, reply: { text: ev.where === "speech" ? ev.message : `Something went wrong: ${ev.message}`, tone: "bad" }, problem: ev.where === "startup" ? ev.message : s.problem }, ev, `Error in ${ev.where}: ${ev.message}`, "bad", ev.trace);
  }
  return s;
}
