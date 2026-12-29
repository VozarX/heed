import { Check as Tick, Circle, LoaderCircle, X } from "lucide-react";
import { Dialog, Switch } from "radix-ui";
import type { ButtonHTMLAttributes, ReactNode } from "react";

type Kind = "main" | "plain" | "stop";
const LOOK: Record<Kind, string> = {
  main: "bg-amber text-amber-ink font-semibold enabled:hover:bg-[#ffc054]",
  plain: "border border-edge bg-panel text-ink enabled:hover:bg-raised",
  stop: "bg-stop text-white font-semibold text-[19px] hover:bg-[#c62c32]",
};
export function Button({ kind = "plain", className = "", ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { kind?: Kind }) {
  return <button type="button" className={`inline-flex min-h-[44px] items-center justify-center gap-2.5 rounded-md px-5 transition-colors ${LOOK[kind]} ${className}`} {...rest} />;
}

export function Mark({ state }: { state: "ok" | "bad" | "now" | "wait" }) {
  if (state === "ok") return <Tick aria-label="yes" className="size-[18px] flex-none text-good" strokeWidth={2.6} />;
  if (state === "bad") return <X aria-label="no" className="size-[18px] flex-none text-bad" strokeWidth={2.6} />;
  if (state === "now") return <LoaderCircle aria-label="now" className="turn size-[18px] flex-none text-amber" strokeWidth={2.4} />;
  return <Circle aria-label="waiting" className="size-[18px] flex-none text-[#7a8894]" strokeWidth={1.8} />;
}

export function Sheet({ title, open, onOpenChange, wide, children }: { title: string; open: boolean; onOpenChange: (o: boolean) => void; wide?: boolean; children: ReactNode }) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/60" />
        <Dialog.Content aria-describedby={undefined} className={`fixed left-1/2 top-1/2 flex max-h-[86vh] w-[calc(100vw-32px)] -translate-x-1/2 -translate-y-1/2 flex-col rounded-lg border border-edge bg-panel ${wide ? "max-w-[1040px]" : "max-w-[560px]"}`}>
          <header className="flex items-center justify-between gap-4 border-b border-rule px-6 py-3">
            <Dialog.Title className="m-0 text-[19px] font-semibold">{title}</Dialog.Title>
            <Dialog.Close className="grid size-11 place-items-center rounded-md text-quiet hover:bg-raised hover:text-ink" aria-label="Close"><X className="size-5" /></Dialog.Close>
          </header>
          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">{children}</div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function Toggle({ id, on, set, title, text }: { id: string; on: boolean; set: (v: boolean) => void; title: string; text: string }) {
  return (
    <div className="flex items-start gap-4 py-3">
      <Switch.Root id={id} checked={on} onCheckedChange={set} className="mt-0.5 h-7 w-12 flex-none rounded-full bg-edge transition-colors data-[state=checked]:bg-amber"><Switch.Thumb className="block size-5 translate-x-1 rounded-full bg-white transition-transform data-[state=checked]:translate-x-6 data-[state=checked]:bg-amber-ink" /></Switch.Root>
      <label htmlFor={id}><span className="block font-semibold">{title}</span><span className="text-quiet">{text}</span></label>
    </div>
  );
}
