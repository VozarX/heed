import { useEffect, useReducer } from "react";
import { empty, reduce, type State } from "./state";

type Act = { kind: "hello"; events: any[]; status: any } | { kind: "event"; ev: any } | { kind: "lost" };
function step(s: State, a: Act): State {
  if (a.kind === "lost") return { ...s, connected: false };
  if (a.kind === "event") return reduce(s, a.ev);
  const s1 = a.events.reduce(reduce, { ...empty, connected: true });
  return a.status ? reduce(s1, { type: "status", t: 0, turn: 0, ...a.status }) : s1;
}

/** The one connection to the server; it comes back by itself. */
export function useHeed(): State {
  const [state, act] = useReducer(step, empty);
  useEffect(() => {
    let ws: WebSocket | null = null, timer = 0, over = false;
    const open = () => {
      ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
      ws.onmessage = (m) => { const ev = JSON.parse(m.data); act(ev.type === "hello" ? { kind: "hello", events: ev.events, status: ev.status } : { kind: "event", ev }); };
      ws.onclose = () => { if (!over) { act({ kind: "lost" }); timer = window.setTimeout(open, 1500); } };
    };
    open();
    return () => { over = true; clearTimeout(timer); ws?.close(); };
  }, []);
  return state;
}

/** '' when it worked, else why not. */
export async function post(path: string, body: unknown = {}): Promise<string> {
  try {
    const r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (r.ok) return "";
    const j = await r.json().catch(() => ({}));
    return j.error ? `Not now: ${j.error}.` : `The server answered with an error (${r.status}).`;
  } catch {
    return "HEED is not running. Start it in WSL and this page connects by itself.";
  }
}
