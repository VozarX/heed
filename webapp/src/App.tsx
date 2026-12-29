import { Mic } from "lucide-react";
import { ToggleGroup } from "radix-ui";
import { useEffect, useRef, useState } from "react";
import { Diagram } from "./diagram";
import { Button, Mark, Sheet, Toggle } from "./parts";
import { post, useHeed } from "./server";
import { plain, relationText, STAGE, type Call, type Stage, type State } from "./state";
import { PictureView, TopView } from "./views";

const VIEWS = [["split", "Top down + wrist"], ["top", "Top down"], ["wrist", "Wrist"], ["three", "3D"], ["works", "How HEED works"]] as const;
type View = (typeof VIEWS)[number][0];
const NEEDS: Record<View, string[]> = { split: ["top", "wrist"], top: ["top"], wrist: ["wrist"], three: ["three"], works: ["top"] };
const keep = <T,>(key: string, first: T): T => { try { const v = localStorage.getItem("heed." + key); return v === null ? first : JSON.parse(v); } catch { return first; } };
const save = (key: string, v: unknown) => { try { localStorage.setItem("heed." + key, JSON.stringify(v)); } catch { /* private window */ } };
const clock = (t: number, from: number) => { const s = Math.max(0, Math.round(t - from)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

function headline(s: State): string {
  if (!s.connected) return "Not connected. Start HEED in WSL and this page connects by itself.";
  if (s.problem) return `HEED could not start: ${s.problem}`;
  if (s.status.sim !== "ready") return "HEED is starting. The simulator takes a few seconds.";
  const i = s.status.info, arm = i.arm ?? "Arm", speech = { loaded: "speech is ready", loading: "speech is still loading", missing: "speech is not available", off: "speech is off" }[s.status.stt] ?? "";
  return `${arm}, simulator. ${s.status.llmOk === false ? "DeepSeek did not answer the last time" : "Camera and DeepSeek are ready"}, ${speech}.`;
}

const LINES: Record<Stage, (s: State) => string> = {
  hear: (s) => s.sentence || "Waiting for you",
  execute: (s) => (s.box === "room" ? "Making room" : s.active ? `The ${plain(s.active)}` : "Move and grip"),
  evaluate: (s) => (s.active ? `Am I holding the ${plain(s.active)}?` : "Am I really holding it?"),
  decide: (s) => (s.box === "replan" ? "A new plan" : s.box === "done" ? "All done" : "Carry on, or try again"),
};

function Stages({ s, open }: { s: State; open: () => void }) {
  const order: Stage[] = ["hear", "execute", "evaluate", "decide"], live = ["thinking", "asking", "running", "stopping", "stopped"].includes(s.phase), now = STAGE[s.box];
  return (
    <button type="button" onClick={open} title="Show how HEED works" className="flex w-full flex-wrap gap-1.5 text-left">
      {order.map((k) => {
        const on = live && k === now, was = live && s.passed.some((b) => STAGE[b] === k);
        return (
          <span key={k} aria-current={on ? "step" : undefined} className={`flex min-h-[62px] min-w-0 flex-[1_1_180px] flex-col justify-center rounded-md px-4 transition-colors ${on ? "bg-amber text-amber-ink" : was ? "bg-raised text-ink" : "bg-panel text-quiet"}`}>
            <b className="text-[17px] font-semibold capitalize">{k}</b><span className="truncate text-[14px]">{LINES[k](s)}</span>
          </span>
        );
      })}
    </button>
  );
}

function Command({ s, auto, ask, tell, box }: { s: State; auto: boolean; ask: boolean; tell: (t: string) => void; box: React.RefObject<HTMLInputElement | null> }) {
  const [text, setText] = useState(""), [recording, setRecording] = useState(false), voice = useRef(false), rec = useRef<MediaRecorder | null>(null), stream = useRef<MediaStream | null>(null), timer = useRef(0);
  const free = s.connected && !s.busy && s.status.sim === "ready";
  const send = async (t = text) => {
    clearTimeout(timer.current);
    if (!t.trim()) return;
    const why = await post("say", { text: t.trim(), approve: ask, source: voice.current ? "voice" : "typed" });
    if (why) tell(why); else { setText(""); voice.current = false; tell(""); }
  };
  useEffect(() => {                                                       // a spoken sentence lands in the box; it can still be changed for two seconds
    if (!s.transcript || Date.now() / 1000 - s.transcript.n > 20) return;
    const t = s.transcript.text;
    setText(t); voice.current = true; box.current?.focus();
    clearTimeout(timer.current);
    if (auto && free) timer.current = window.setTimeout(() => send(t), 2000);
  }, [s.transcript?.n]);
  const start = async () => {
    if (rec.current) return;
    try { stream.current ??= await navigator.mediaDevices.getUserMedia({ audio: true }); } catch { tell("The browser did not give access to the microphone."); return; }
    const chunks: Blob[] = [], r = (rec.current = new MediaRecorder(stream.current));
    r.ondataavailable = (e) => chunks.push(e.data);
    r.onstop = async () => {
      rec.current = null; setRecording(false);
      const blob = new Blob(chunks, { type: r.mimeType || "audio/webm" });
      try { const j = await (await fetch("/api/audio", { method: "POST", headers: { "Content-Type": blob.type }, body: blob })).json(); if (!j.ok) tell(`I did not catch that (${j.reason}).`); } catch { tell("The recording did not reach HEED."); }
    };
    r.start(); setRecording(true); tell("");
  };
  const stop = () => { const r = rec.current; if (r?.state === "recording") setTimeout(() => r.state === "recording" && r.stop(), 250); };
  const speech = s.status.stt === "loaded";
  return (
    <form className="flex flex-wrap items-stretch gap-2.5" onSubmit={(e) => { e.preventDefault(); send(); }}>
      <label htmlFor="say" className="sr-only">Tell HEED what to do</label>
      <input id="say" ref={box} value={text} autoComplete="off" onChange={(e) => { clearTimeout(timer.current); voice.current = false; setText(e.target.value); }} placeholder={s.busy ? "HEED is busy with your last sentence" : s.phase === "stopped" ? "Or tell HEED something new" : "Tell HEED what to do"}
        className="min-h-[54px] min-w-0 flex-[1_1_280px] rounded-lg border border-edge bg-panel px-[18px] text-[17px] text-ink placeholder:text-quiet" />
      <Button disabled={!speech || !free} title={speech ? undefined : "The speech model is not loaded"} className={`min-h-[54px] rounded-lg select-none touch-none ${recording ? "!bg-stop !text-white" : ""}`} onPointerDown={(e) => { e.preventDefault(); start(); }} onPointerUp={stop} onPointerLeave={stop} onPointerCancel={stop}
        onKeyDown={(e) => { if (e.key === " " && !e.repeat) { e.preventDefault(); start(); } }} onKeyUp={(e) => { if (e.key === " ") stop(); }}><Mic className="size-[18px]" />{recording ? "Listening" : "Hold to talk"}</Button>
      <Button kind="main" type="submit" disabled={!free || !text.trim()} className="min-h-[54px] rounded-lg px-8">Send</Button>
    </form>
  );
}

function Now({ s, tell, change }: { s: State; tell: (t: string) => void; change: () => void }) {
  const go = async (path: string, body?: unknown) => tell(await post(path, body));
  const H = ({ children, bad }: { children: React.ReactNode; bad?: boolean }) => <h2 className={`mb-3 text-[19px] font-semibold leading-[1.3] text-pretty ${bad ? "text-bad" : ""}`}>{children}</h2>;
  if (s.phase === "stopped" || s.phase === "stopping")
    return <><H bad>{s.phase === "stopping" ? "Stopping" : "The arm has stopped"}</H>{s.phase === "stopped" && <><p className="mb-3.5">It holds still where it is.</p>
      <div className="flex flex-wrap gap-2.5">{s.relations.length > 0 && <Button kind="main" disabled={s.busy} className="min-h-[52px] flex-[1_1_130px]" onClick={() => go("resume")}>Carry on</Button>}<Button disabled={s.busy} className="min-h-[52px] flex-[1_1_130px]" onClick={() => go("home")}>{s.relations.length ? "Drop the plan" : "Back to rest"}</Button></div>
      <p className="mt-3 text-[14px] text-quiet">The arm first goes back to its rest position, and puts down what it holds.</p></>}</>;
  if (s.phase === "asking")
    return <><H>Shall I start?</H><p className="mb-3.5 text-quiet">Nothing moves until you say yes.</p><div className="flex flex-wrap gap-2.5"><Button kind="main" className="min-h-[52px] flex-[1_1_150px]" onClick={() => go("approve", { run: true })}>Yes, start</Button><Button className="min-h-[52px] flex-[1_1_110px]" onClick={async () => { await go("approve", { run: false }); change(); }}>Change it</Button></div></>;
  if (s.phase === "thinking" && s.title)
    return <><H>{s.title}</H><p className="flex items-center gap-3 text-quiet"><Mark state="now" />{s.relations.length ? "What is already done stays done." : "One moment."}</p></>;
  if (s.phase === "thinking")
    return <><H>{s.box === "look" ? "Looking at the table" : "Writing a plan"}</H><ul className="flex flex-col gap-2.5"><li className="flex items-center gap-3"><Mark state={s.box === "look" ? "now" : "ok"} />DeepSeek names the things, SAM 2 outlines them</li><li className="flex items-center gap-3"><Mark state={s.box === "look" ? "wait" : "now"} />DeepSeek turns your sentence into steps</li></ul></>;
  if (s.phase === "running" || (s.busy && s.title))
    return <><H>{s.title || "Working out the first step"}</H><ul className="flex flex-col gap-2.5">{s.checks.map((c) => <li key={c.id} className="flex items-start gap-3"><Mark state={c.state} /><span className="min-w-0 text-pretty">{c.text}</span></li>)}</ul></>;
  if (s.reply)
    return <><H bad={s.reply.tone === "bad"}>{s.reply.tone === "ask" ? "I have a question" : s.reply.tone === "good" ? "Done" : s.reply.tone === "bad" ? "That did not work" : "HEED"}</H>{!(s.reply.tone === "good" && s.reply.text === "Done.") && <p className="text-pretty">{s.reply.text}</p>}
      {s.reply.tone === "ask" && <p className="mt-2 text-[14px] text-quiet">Type or say your answer below.</p>}
      {s.leftovers.map((o) => <div key={o.id} className="mt-3"><p className="mb-2">I left the {plain(o.label || o.id)} alone.</p><Button onClick={() => go("answer", { kind: "leave", choice: "tidy", id: o.id, label: o.label, destination: o.destination })}>Put it in the {plain(o.destination)}</Button></div>)}</>;
  return <><H>{s.status.sim === "ready" ? "Ready" : "Starting"}</H><p className="text-quiet text-pretty">{s.things.length ? `I see ${s.things.length === 1 ? "one thing" : `${s.things.length} things`} on the table. Tell me what to do with ${s.things.length === 1 ? "it" : "them"}.` : "Tell me what to do with the things on the table."}</p></>;
}

function CallList({ calls }: { calls: Call[] }) {
  const [open, setOpen] = useState<number | null>(null);
  if (!calls.length) return <p className="text-quiet">No calls yet.</p>;
  const total = calls.reduce((a, c) => a + c.cost, 0), what: Record<string, string> = { look: "Find the things", plan: "Write the goal", repair: "Correct the goal", replan: "New plan" };
  return (
    <>
      <p className="mb-4">{calls.length} {calls.length === 1 ? "call" : "calls"}, ${total.toFixed(4)} together.</p>
      <div className="overflow-x-auto"><table className="w-full border-collapse text-left [&_td]:px-3 [&_td]:py-2.5 [&_th]:px-3 [&_th]:py-2">
        <thead><tr className="border-b border-edge text-[14px] text-quiet"><th className="font-medium">What for</th><th className="text-right font-medium">Tokens</th><th className="text-right font-medium">Seconds</th><th className="text-right font-medium">Cost</th><th /></tr></thead>
        <tbody>{[...calls].reverse().map((c) => (
          <tr key={c.n} className="border-b border-rule align-top"><td>{what[c.kind] ?? c.kind}{c.error && <span className="block text-bad">{c.error}</span>}</td><td className="text-right font-mono text-[14px]">{c.tokens}</td><td className="text-right font-mono text-[14px]">{c.latency.toFixed(1)}</td><td className="text-right font-mono text-[14px]">${c.cost.toFixed(5)}</td>
            <td className="!py-0 text-right"><button type="button" className="min-h-11 text-sky underline underline-offset-4" aria-expanded={open === c.n} onClick={() => setOpen(open === c.n ? null : c.n)}>{open === c.n ? "Hide" : "Read"}</button></td></tr>
        ))}</tbody></table></div>
      {open !== null && calls.filter((c) => c.n === open).map((c) => <div key={c.n} className="mt-5">{[...c.messages, { role: "answer", content: c.reply }].map((m, i) => <section key={i} className="mb-4"><h3 className="mb-1 font-semibold capitalize">{m.role}</h3><pre className="overflow-x-auto whitespace-pre-wrap rounded-md bg-ground p-3 font-mono text-[13px]">{m.content}</pre></section>)}</div>)}
    </>
  );
}

function Setup({ s, auto, setAuto, ask, setAsk, tell, close }: { s: State; auto: boolean; setAuto: (v: boolean) => void; ask: boolean; setAsk: (v: boolean) => void; tell: (t: string) => void; close: () => void }) {
  const i = s.status.info, [seed, setSeed] = useState(String(i.seed ?? 9600));
  const rows: [string, string][] = [["Arm", `${i.arm ?? "?"}, simulator`], ["Finds things with", String(i.eyes ?? "?")], ["Plans with", s.status.llm || "DeepSeek"], ["Speech", s.status.stt], ["Things on the table", String(i.objects ?? "?").replace(/^unseen:(\d+)$/, "$1 it has never seen")]];
  return (
    <>
      <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5">{rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-quiet">{k}</dt><dd className="m-0">{v}</dd></div>)}</dl>
      <div className="mt-5 border-t border-rule pt-3">
        <Toggle id="ask" on={ask} set={setAsk} title="Ask me before moving" text="Leave this on for the real arm. Off: HEED starts as soon as it has a plan." />
        <Toggle id="auto" on={auto} set={setAuto} title="Send speech by itself" text="Two seconds after you stop talking. Off: you press Send." />
      </div>
      <form className="mt-3 border-t border-rule pt-5" onSubmit={async (e) => { e.preventDefault(); const why = await post("reset", { seed: parseInt(seed, 10) || 0 }); tell(why); if (!why) close(); }}>
        <h3 className="mb-1 font-semibold">Lay the table again</h3><p className="mb-3 text-quiet">The same number always gives the same layout.</p>
        <div className="flex gap-2.5"><label htmlFor="seed" className="sr-only">Layout number</label><input id="seed" inputMode="numeric" value={seed} onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))} className="min-h-[44px] w-32 rounded-md border border-edge bg-ground px-3 font-mono text-ink" /><Button type="submit" disabled={s.busy}>Lay the table</Button></div>
      </form>
    </>
  );
}

export function App() {
  const s = useHeed(), input = useRef<HTMLInputElement>(null);
  const [view, setView] = useState<View>(() => keep("view", "split")), [sheet, setSheet] = useState<"" | "log" | "calls" | "setup">(""), [note, tell] = useState("");
  const [ask, setAskNow] = useState(true), [auto, setAutoNow] = useState(() => keep("auto", true));          // asking first is on again at every start
  const setAuto = (v: boolean) => { setAutoNow(v); save("auto", v); };
  const pick = (v: View) => { setView(v); save("view", v); };
  const ready = s.connected && s.status.sim === "ready";
  useEffect(() => { if (ready) post("views", { views: NEEDS[view] }); }, [view, ready]);
  const recent = s.log.slice(-5), running = s.phase === "running";
  return (
    <div className="flex min-h-full flex-col gap-3 p-3.5">
      <header className="flex flex-wrap items-center gap-x-5 gap-y-2.5 px-1.5">
        <h1 className="m-0 text-[22px] font-semibold tracking-[0.16em]">HEED</h1>
        <p className={`m-0 flex-[1_1_260px] text-[14px] ${s.connected && !s.problem ? "text-quiet" : "text-bad"}`}>{headline(s)}</p>
        <Button className="!bg-transparent hover:!bg-raised" onClick={() => setSheet("setup")}>Setup</Button>
        <Button kind="stop" className="min-h-[48px] px-8" onClick={async () => tell(await post("stop"))}>Stop the arm</Button>
      </header>
      <div className="flex min-h-0 flex-1 flex-wrap gap-3.5">
        <main className="flex min-w-0 flex-[999_1_640px] flex-col gap-2.5">
          <ToggleGroup.Root type="single" value={view} onValueChange={(v) => v && pick(v as View)} aria-label="Choose a view" className="flex flex-wrap gap-1 self-start rounded-lg bg-panel p-1">
            {VIEWS.map(([id, name]) => <ToggleGroup.Item key={id} value={id} className="min-h-11 rounded-md px-4 hover:bg-raised data-[state=on]:bg-ink data-[state=on]:font-semibold data-[state=on]:text-ground">{name}</ToggleGroup.Item>)}
          </ToggleGroup.Root>
          <div className="flex min-h-[380px] flex-1 flex-wrap gap-2.5">
            {(view === "split" || view === "top") && <TopView s={s} className="min-w-0 flex-[3_1_340px]" />}
            {view === "split" && (
              <div className="flex min-w-0 flex-[2_1_300px] flex-col gap-2.5">
                <PictureView src={s.frames.wrist} name="Wrist camera" missing="No wrist camera" className="flex-1" />
                <section aria-label="Latest steps" className="rounded-lg bg-panel px-4 py-3"><ol className="flex min-h-[127px] flex-col gap-1.5">
                  {recent.map((e, i) => <li key={i} className="flex gap-3"><span className="w-10 flex-none font-mono text-[14px] leading-[21px] text-quiet">{clock(e.t, s.began || s.log[0].t)}</span><span className={`min-w-0 truncate ${e.tone === "bad" ? "text-bad" : ""}`} title={e.text}>{e.text}</span></li>)}
                </ol></section>
              </div>
            )}
            {view === "wrist" && <PictureView src={s.frames.wrist} name="Wrist camera" missing="No wrist camera" className="min-h-[380px] flex-1" />}
            {view === "three" && <PictureView src={s.frames.three} name="3D view" missing="Drawing the 3D view" focus="50% 45%" className="min-h-[380px] flex-1" />}
            {view === "works" && <Diagram s={s} />}
          </div>
          <Stages s={s} open={() => pick("works")} />
          <Command s={s} auto={auto} ask={ask} tell={tell} box={input} />
        </main>
        <aside className="flex min-w-0 flex-[1_1_330px] flex-col rounded-lg bg-panel">
          <section className="px-[22px] pb-[18px] pt-5"><p className="text-[14px] text-quiet">You said</p><p className="mt-1 text-[19px] leading-[1.35] text-pretty">{s.sentence || "Nothing yet"}</p></section>
          {s.relations.length > 0 && (
            <section className="border-t border-rule px-[22px] py-[18px]">
              <h2 className="mb-2.5 text-[16px] font-semibold">{s.phase === "asking" ? "My plan" : "Plan"}</h2>
              <ol className="flex flex-col gap-1">{s.relations.map((r) => <li key={r.key} className={`flex items-start gap-3 rounded-md px-3 py-2.5 ${r.state === "running" && running ? "bg-amber-deep text-amber-soft" : ""}`}><Mark state={r.state === "met" ? "ok" : r.state === "failed" ? "bad" : r.state === "running" && running ? "now" : "wait"} /><span className="min-w-0">{relationText(r)}</span></li>)}</ol>
              {s.say && <p className="mt-2.5 text-[14px] text-quiet text-pretty">{s.say}</p>}
            </section>
          )}
          <section aria-live="polite" className="flex-1 border-t border-rule px-[22px] py-5"><Now s={s} tell={tell} change={() => input.current?.focus()} />{note && <p className="mt-4 text-bad text-pretty">{note}</p>}</section>
          <p className="px-[22px] pb-3.5 text-[14px] text-quiet text-pretty">On the real robot, always keep a hand near the emergency stop.</p>
          <footer className="flex flex-wrap justify-between gap-x-5 border-t border-rule px-[22px] py-1.5 text-[14px]">
            <button type="button" className="min-h-11 text-sky underline underline-offset-4" onClick={() => setSheet("log")}>Full log</button>
            <button type="button" className="min-h-11 text-sky underline underline-offset-4" onClick={() => setSheet("calls")}>DeepSeek calls, ${s.status.cost.toFixed(4)}</button>
          </footer>
        </aside>
      </div>
      <Sheet title="Setup" open={sheet === "setup"} onOpenChange={(o) => setSheet(o ? "setup" : "")}><Setup s={s} auto={auto} setAuto={setAuto} ask={ask} setAsk={setAskNow} tell={tell} close={() => setSheet("")} /></Sheet>
      <Sheet title="DeepSeek calls and cost" wide open={sheet === "calls"} onOpenChange={(o) => setSheet(o ? "calls" : "")}><CallList calls={s.calls} /></Sheet>
      <Sheet title="Full log" wide open={sheet === "log"} onOpenChange={(o) => setSheet(o ? "log" : "")}>
        <ol className="flex flex-col">{s.log.map((e, i) => <li key={i} className="flex gap-4 border-b border-rule py-2"><span className="w-12 flex-none font-mono text-[14px] leading-[21px] text-quiet">{clock(e.t, s.log[0].t)}</span><div className="min-w-0 flex-1"><span className={e.tone === "bad" ? "text-bad" : e.tone === "good" ? "text-good" : ""}>{e.text}</span>{e.detail && <details className="mt-1 text-[14px] text-quiet"><summary className="cursor-pointer">Details</summary><pre className="mt-1 overflow-x-auto whitespace-pre-wrap font-mono text-[13px]">{e.detail}</pre></details>}</div></li>)}</ol>
      </Sheet>
    </div>
  );
}
