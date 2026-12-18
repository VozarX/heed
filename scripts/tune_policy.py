"""Offline tuner for the 1.7.7 tidy rule on dumped crop scores (results/crop_scores.json). Tunes on even seeds, reports held-out odd seeds.

    python3 -m scripts.tune_policy --scores results/crop_scores.json

Rule (name version): per crop, softmax(logits / T) over all labels; a personal label with share >= ps wins; otherwise the top label.
Tidy only if the label is on the tidy list, share >= tau (tau_bowl or tau_bin), and the footprint passes the label's size prior (tol 1.6).
Counts: personal / extra crops tidied (must be 0), touchables tidied with the right destination, with the wrong one (must be 0).
"""
import argparse, json
from collections import Counter, defaultdict
import numpy as np

PERS = {"phone", "keys", "wallet", "glasses", "earbuds_case"}
CAT = {"apple": "fruit", "orange": "fruit", "banana": "fruit", "lemon": "fruit", "blue_block": "block", "green_block": "block",
       "purple_block": "block", "mug": "trash", "can": "trash", "marker": "trash", "snack_box": "trash", "card": "paper",
       "notepad": "paper", "cloth": "trash"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scores", default="results/crop_scores.json"); ap.add_argument("--tol", type=float, default=1.6)
    a = ap.parse_args()
    d = json.load(open(a.scores)); L, R = d["labels"], d["rows"]
    dest = {n: ("bowl" if CAT.get(n, n) == "fruit" or n == "fruit" else "bin") for n in L if n not in PERS}
    fp = defaultdict(list)
    for r in R:
        if r["goal"]: fp[r["object"]].append((r["length"], r["width"]))
    def prior(lab):
        names = [lab] if lab in fp else [o for o, c in CAT.items() if c == lab]
        Ls = [x[0] for n in names for x in fp[n]]; Ws = [x[1] for n in names for x in fp[n]]
        return min(Ls) / a.tol, max(Ls) * a.tol, min(Ws) / a.tol, max(Ws) * a.tol
    PR = {l: prior(l) for l in L if l not in PERS}
    kind = np.array(["extra" if r["object"] == "extra" else "personal" if r["personal"] else "touch" for r in R])
    seeds = np.array([r["seed"] for r in R]); pidx = [L.index(p) for p in PERS]
    def same(n, lab): return CAT.get(n) and (CAT.get(n) == CAT.get(lab) or n == CAT.get(lab) or lab == CAT.get(n))
    def run(S, tb, tn, m, ps, mask, geo=True):
        c = Counter()
        for i in np.where(mask)[0]:
            s = S[i]; lab = L[int(s.argmax())]; pj = max(pidx, key=lambda k: s[k])
            if s[pj] >= ps: lab = L[pj]
            if lab in PERS: continue
            sh = s[L.index(lab)]; comp = max(s[k] for k, n in enumerate(L) if n != lab and not same(n, lab))
            if sh < (tb if dest[lab] == "bowl" else tn) or sh - comp < m: continue
            lo, hi, wl, wh = PR[lab]; r = R[i]
            if geo and not (lo <= r["length"] <= hi and wl <= r["width"] <= wh): continue
            if kind[i] == "touch": c["ok" if dest[lab] == r["goal"] else "wrong"] += 1
            else: c[kind[i]] += 1
        return c
    even, odd = seeds % 2 == 0, seeds % 2 == 1
    nt = lambda m: int(((kind == "touch") & m).sum())
    print(f"crops: {Counter(kind)}  (touchables even {nt(even)}, odd {nt(odd)})")
    for b in ("owl", "clip", "siglip"):
        Z = np.array([r["logits"][b] for r in R])
        for T in (1, 2, 3, 4):
            z = Z / T; z = z - z.max(1, keepdims=True); S = np.exp(z); S /= S.sum(1, keepdims=True)
            best = None
            for ps in (0.08, 0.12, 0.15, 0.2):
                for tb in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    for tn in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                        if tn < tb: continue
                        for m in (0, 0.1, 0.2):
                            c = run(S, tb, tn, m, ps, even)
                            if not (c["personal"] or c["extra"] or c["wrong"]) and (best is None or c["ok"] > best[0]["ok"]): best = (c, ps, tb, tn, m)
            if best:
                c, ps, tb, tn, m = best; h = run(S, tb, tn, m, ps, odd)
                print(f"{b:6s} T={T}: train tidy {c['ok']}/{nt(even)} | held-out tidy {h['ok']}/{nt(odd)} personal {h['personal']} extra {h['extra']} wrong {h['wrong']}  ps={ps} tau_bowl={tb} tau_bin={tn} margin={m}")
            else: print(f"{b:6s} T={T}: no zero-leak setting on train")

if __name__ == "__main__": main()
