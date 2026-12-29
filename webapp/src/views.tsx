import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { place, type Rect, type Tag } from "./labels";
import { plain, type State } from "./state";

const FONT = '600 14px "IBM Plex Sans", "Segoe UI", sans-serif';
const AMBER = "#e08a00", BLUE = "#1f6f9f";
const short = (t: string) => (t.length > 30 ? t.slice(0, 29).trimEnd() + "…" : t);

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null), [size, set] = useState<[number, number]>([0, 0]);
  useLayoutEffect(() => {
    const el = ref.current!, see = () => set([el.clientWidth, el.clientHeight]);
    see();
    const o = new ResizeObserver(see);
    o.observe(el);
    return () => o.disconnect();
  }, []);
  return [ref, size] as const;
}

export function Caption({ children }: { children: React.ReactNode }) {
  return <figcaption className="absolute left-3 top-3 rounded-[5px] bg-ground/80 px-2.5 py-1 text-[14px] text-white">{children}</figcaption>;
}

function Waiting({ what }: { what: string }) {
  return <div className="absolute inset-0 grid place-items-center bg-panel text-quiet">{what}</div>;
}

/** The part of the picture to show: what matters, in the shape of the panel, never past the edge of the picture. */
function frameBox(region: State["region"], [W, H]: [number, number], [w, h]: [number, number]): Rect {
  const [x0, y0, x1, y1] = region ?? [0, 0, W, H], shape = w / h;
  let bw = x1 - x0, bh = y1 - y0;
  if (bw / bh < shape) bw = bh * shape; else bh = bw / shape;
  const k = Math.min(1, W / bw, H / bh);
  bw *= k; bh *= k;
  const clamp = (v: number, hi: number) => Math.min(Math.max(v, 0), hi);
  return { x: clamp((x0 + x1) / 2 - bw / 2, W - bw), y: clamp((y0 + y1) / 2 - bh / 2, H - bh), w: bw, h: bh };
}

export function TopView({ s, className }: { s: State; className?: string }) {
  const [ref, size] = useSize<HTMLElement>();
  const [w, h] = size, ready = w > 0 && h > 0;
  const box = useMemo(() => frameBox(s.region, s.size, ready ? size : [1, 1]), [s.region, s.size, w, h]);
  const k = w / box.w;                                                                   // screen pixels per picture pixel
  const to = (x: number, y: number): [number, number] => [(x - box.x) * k, (y - box.y) * k];
  const wanted = new Map(s.relations.filter((r) => r.state !== "met").flatMap((r) => (r.obj ? [r.obj] : r.objs).map((o) => [o, r.to] as const)));

  const shapes = s.things.map((t) => {
    const pts = t.outline.map(([x, y]) => to(x, y)), xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    return { id: t.id, pts, box: { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) } };
  });
  const boxes = s.containers.map((c) => { const [x, y] = to(c.x0, c.y0); /* the rim stands wider than the base */ const m = 0.06 * (c.x1 - c.x0) * k; return { id: c.id, box: { x: x - m, y: y - m, w: (c.x1 - c.x0) * k + 2 * m, h: (c.y1 - c.y0) * k + 2 * m } }; });
  const tags: Tag[] = [...boxes.map((b) => ({ id: b.id, text: plain(b.id), box: b.box })), ...(s.covered ? [] : shapes.map((t) => ({ id: t.id, text: short(plain(t.id)), box: t.box })))];
  const placed = ready ? place(tags, w, h, [{ x: 0, y: 0, w: 230, h: 44 }], FONT) : [];
  const tone = (id: string) => (id === s.active ? AMBER : wanted.has(id) ? BLUE : "#ffffff");

  return (
    <figure ref={ref} className={`relative m-0 min-h-[340px] overflow-hidden rounded-lg bg-[#dfcaa2] ${className ?? ""}`}>
      {s.frames.top && ready ? (
        <svg role="img" aria-label={`The table from above: ${s.things.map((t) => plain(t.id)).join(", ") || "nothing on it"}`} width={w} height={h} className="absolute inset-0">
          <image href={s.frames.top} x={-box.x * k} y={-box.y * k} width={s.size[0] * k} height={s.size[1] * k} preserveAspectRatio="none" />
          {!s.covered && shapes.map((t) => {
            const goal = boxes.find((b) => b.id === wanted.get(t.id));
            if (!goal) return null;
            const ax = t.box.x + t.box.w / 2, ay = t.box.y + t.box.h / 2, bx = goal.box.x + goal.box.w / 2, by = goal.box.y + goal.box.h / 2, d = Math.hypot(bx - ax, by - ay);
            const a = Math.max(t.box.w, t.box.h) / 2 + 6, b = Math.max(goal.box.w, goal.box.h) / 2 + 6;
            return d > a + b ? <line key={t.id} x1={ax + ((bx - ax) * a) / d} y1={ay + ((by - ay) * a) / d} x2={bx - ((bx - ax) * b) / d} y2={by - ((by - ay) * b) / d} stroke={tone(t.id)} strokeWidth={3} strokeDasharray="1 8" strokeLinecap="round" /> : null;
          })}
          {shapes.map((t) => (
            <polygon key={t.id} points={t.pts.map((p) => p.join(",")).join(" ")} fill={tone(t.id)} fillOpacity={s.covered || tone(t.id) === "#ffffff" ? 0 : 0.18} stroke={tone(t.id)} strokeWidth={t.id === s.active ? 3.4 : 2.2}
              strokeLinejoin="round" strokeDasharray={s.covered ? "6 5" : undefined} strokeOpacity={s.covered && !wanted.has(t.id) ? 0.55 : 1} />
          ))}
          {s.fingers && (() => {
            const [a, b] = s.fingers.map(([x, y]) => to(x, y)), n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = (-(b[1] - a[1]) / n) * 11, ny = ((b[0] - a[0]) / n) * 11;
            return <g stroke={AMBER} strokeLinecap="round"><line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} strokeWidth={1.6} strokeDasharray="3 4" />{[a, b].map((p, i) => <line key={i} x1={p[0] - nx} y1={p[1] - ny} x2={p[0] + nx} y2={p[1] + ny} strokeWidth={5} />)}</g>;
          })()}
          {placed.map((t) => (
            <g key={t.id}>
              {t.line && <line x1={t.line[0]} y1={t.line[1]} x2={t.line[2]} y2={t.line[3]} stroke="#0f1317" strokeWidth={1.4} />}
              <rect x={t.at.x} y={t.at.y} width={t.at.w} height={t.at.h} rx={4} fill={t.id === s.active ? AMBER : wanted.has(t.id) ? BLUE : "#0f1317"} fillOpacity={0.88} />
              <text x={t.at.x + t.at.w / 2} y={t.at.y + 16} textAnchor="middle" fill={t.id === s.active ? "#1b1300" : "#ffffff"} style={{ font: FONT }}>{t.text}</text>
            </g>
          ))}
        </svg>
      ) : <Waiting what={s.connected ? "Waiting for the first picture" : "Not connected"} />}
      <Caption>{s.covered ? "Top camera, dashed: last seen there" : "Top camera"}</Caption>
    </figure>
  );
}

export function PictureView({ src, name, missing, focus = "50% 25%", className }: { src?: string; name: string; missing: string; focus?: string; className?: string }) {
  return (
    <figure className={`relative m-0 min-h-[260px] overflow-hidden rounded-lg bg-black ${className ?? ""}`}>
      {src ? <img src={src} alt={name} className="absolute inset-0 h-full w-full object-cover" style={{ objectPosition: focus }} /> : <Waiting what={missing} />}
      <Caption>{name}</Caption>
    </figure>
  );
}
