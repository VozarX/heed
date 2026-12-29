import { useLayoutEffect, useRef, useState } from "react";
import { STAGE, type Box, type Stage, type State } from "./state";

const X = [24, 284, 544, 804], Y = [62, 186, 310, 434], W = 190, H = 84;
const HEAD: [Stage, string][] = [["hear", "Hear"], ["execute", "Execute"], ["evaluate", "Evaluate"], ["decide", "Decide"]];
const CARDS: [Box, number, number, string, string][] = [
  ["talk", 0, 0, "You speak or type", "Whisper turns speech into text"], ["look", 0, 1, "Look at the table", "DeepSeek names, SAM 2 outlines"], ["goal", 0, 2, "Write the goal", "DeepSeek, one sentence and steps"], ["yes", 0, 3, "You say yes", "Nothing moves before that"],
  ["next", 1, 3, "Pick the next step", "HEED’s own code, no AI"], ["grip", 1, 2, "Find a grip", "From the depth picture"], ["room", 1, 1, "Make room", "Only if neighbours are in the way"], ["move", 1, 0, "Move and grip", "UR5e and two fingers"],
  ["fingers", 2, 0, "Feel", "Do the fingers hold something?"], ["gone", 2, 1, "Look again", "Has it left its place?"], ["others", 2, 2, "Check the rest", "Did anything else move?"],
  ["verdict", 3, 2, "Did it work?", "HEED’s own code, no AI"], ["again", 3, 3, "Carry on or retry", "Up to three grips"], ["replan", 3, 1, "Stuck", "DeepSeek writes a new goal, back to Hear"], ["done", 3, 0, "Done", "No step left, HEED tells you"],
];
const mx = (c: number) => X[c] + W / 2, my = (r: number) => Y[r] + H / 2, r = (c: number) => X[c] + W;
const ARROWS: [number, number, number, number][] = [
  ...[0, 1, 2].map((i) => [mx(0), Y[i] + H, mx(0), Y[i + 1]] as [number, number, number, number]), [r(0), my(3) - 14, X[1], my(3) - 14],
  ...[3, 2, 1].map((i) => [mx(1), Y[i], mx(1), Y[i - 1] + H] as [number, number, number, number]), [r(1), my(0), X[2], my(0)],
  ...[0, 1].map((i) => [mx(2), Y[i] + H, mx(2), Y[i + 1]] as [number, number, number, number]), [r(2), my(2), X[3], my(2)],
  [mx(3), Y[2] + H, mx(3), Y[3]], [mx(3), Y[2], mx(3), Y[1] + H], [X[3], my(3), r(1), my(3)],
];

/** How HEED works, with the box it is in now lit up. */
export function Diagram({ s }: { s: State }) {
  const ref = useRef<HTMLDivElement>(null), [k, setK] = useState(1), now = STAGE[s.box], live = s.phase !== "idle" && s.phase !== "starting";
  useLayoutEffect(() => {
    const el = ref.current!, fit = () => setK(Math.min(el.clientWidth / 1018, el.clientHeight / 536, 1.5));
    fit();
    const o = new ResizeObserver(fit);
    o.observe(el);
    return () => o.disconnect();
  }, []);
  return (
    <div ref={ref} className="relative min-h-[420px] flex-1 basis-full overflow-hidden">
      <div className="absolute left-1/2 top-1/2" style={{ width: 1018, height: 536, transform: `translate(-50%, -50%) scale(${k})` }}>
        {HEAD.map(([stage, name], i) => (
          <div key={stage} className="absolute top-0 rounded-lg" style={{ left: X[i] - 14, width: W + 28, height: 536, background: live && stage === now ? "#3a3019" : "#1a2026" }}>
            <h3 className="m-0 px-[14px] pt-4 text-[20px] font-semibold leading-7" style={{ color: live && stage === now ? "#ffc861" : "#edf1f4" }}>{name}</h3>
          </div>
        ))}
        <svg aria-hidden="true" className="absolute inset-0" width={1018} height={536}>
          <defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#8b99a5" /></marker></defs>
          {ARROWS.map((a, i) => <line key={i} x1={a[0]} y1={a[1]} x2={a[2]} y2={a[3]} stroke="#8b99a5" strokeWidth={1.8} markerEnd="url(#tip)" />)}
        </svg>
        {CARDS.map(([id, c, row, title, text]) => {
          const on = live && id === s.box, was = live && s.passed.includes(id);
          return (
            <div key={id} aria-current={on ? "step" : undefined} className="absolute flex flex-col justify-center rounded-md px-3" style={{ left: X[c], top: Y[row], width: W, height: H, transition: "background-color .25s, color .25s",
              background: on ? "#ffb02e" : was ? "#2b3842" : "#151a1f", color: on ? "#1b1300" : was ? "#edf1f4" : "#c3ccd3", border: `1px solid ${on ? "#ffb02e" : was ? "#8cc4e8" : "#55636e"}` }}>
              <b className="text-[16px] font-semibold leading-[1.3]">{title}</b><span className="text-[13.5px] leading-[1.3]">{text}</span>
            </div>
          );
        })}
        <div className="absolute w-[170px] text-center text-[13px] leading-4 text-quiet" style={{ left: X[2] + W / 2 - 85, top: my(3) - 28 }}>next step, or a new grip</div>
      </div>
    </div>
  );
}
