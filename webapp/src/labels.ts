// Where the name tags go: beside their thing, never over another tag, a thing or a container.
export type Rect = { x: number; y: number; w: number; h: number };
export type Tag = { id: string; text: string; box: Rect };
export type Placed = Tag & { at: Rect; line: [number, number, number, number] | null };

const overlap = (a: Rect, b: Rect) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));

let ctx: CanvasRenderingContext2D | null = null;
export function textWidth(text: string, font: string): number {
  ctx ??= document.createElement("canvas").getContext("2d")!;
  ctx.font = font;
  return ctx.measureText(text).width;
}

export function place(tags: Tag[], width: number, height: number, blocked: Rect[], font: string, h = 22): Placed[] {
  const things = tags.map((t) => t.box), out: Placed[] = [];
  const room = (t: Tag) => Math.min(...tags.filter((o) => o !== t).map((o) => Math.hypot(o.box.x + o.box.w / 2 - t.box.x - t.box.w / 2, o.box.y + o.box.h / 2 - t.box.y - t.box.h / 2)), 1e4);
  for (const t of [...tags].sort((a, b) => room(a) - room(b))) {                      // the most crowded choose first
    const w = Math.ceil(textWidth(t.text, font)) + 14, b = t.box, cx = b.x + b.w / 2, cy = b.y + b.h / 2;
    let best: { cost: number; at: Rect; gap: number } | null = null;
    for (const gap of [5, 16, 30, 48, 70, 96]) {
      const spots: [number, number, number][] = [
        [cx - w / 2, b.y - gap - h, 0], [cx - w / 2, b.y + b.h + gap, 1], [b.x + b.w + gap, cy - h / 2, 2], [b.x - gap - w, cy - h / 2, 2],
        [b.x + b.w + gap * 0.6, b.y - gap * 0.6 - h, 3], [b.x - gap * 0.6 - w, b.y - gap * 0.6 - h, 3], [b.x + b.w + gap * 0.6, b.y + b.h + gap * 0.6, 3], [b.x - gap * 0.6 - w, b.y + b.h + gap * 0.6, 3],
      ];
      for (const [x, y, taste] of spots) {
        const at = { x, y, w, h }, pad = { x: x - 3, y: y - 3, w: w + 6, h: h + 6 };
        const outside = w * h - overlap(at, { x: 4, y: 4, w: width - 8, h: height - 8 });
        const hit = out.reduce((s, o) => s + overlap(pad, o.at), 0) * 3 + things.reduce((s, o) => s + overlap(pad, o), 0) * 2 + blocked.reduce((s, o) => s + overlap(pad, o), 0) * 3 + outside * 4;
        const cost = hit + (hit > 0 ? 60 : 0) + gap * 1.5 + taste * 3;
        if (!best || cost < best.cost) best = { cost, at, gap };
      }
    }
    const a = best!.at, far = best!.gap > 16;
    const px = Math.min(Math.max(cx, a.x), a.x + a.w), py = cy < a.y ? a.y : cy > a.y + a.h ? a.y + a.h : a.y + a.h / 2;
    out.push({ ...t, at: a, line: far ? [px, py, Math.min(Math.max(px, b.x), b.x + b.w), Math.min(Math.max(py, b.y), b.y + b.h)] : null });
  }
  return out;
}
