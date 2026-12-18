"""Few-shot prototypes on frozen SigLIP, tuned offline (checklist 1.7.7). Enrol k crops per hero object from even seeds, tune on the rest of the even seeds,
report held-out odd seeds. python3 -m scripts.tune_prototypes --scores results/crop_scores.json --embeds results/crop_embeds.npz"""
import numpy as np, json, sys
from collections import Counter, defaultdict
import importlib.util
# load rows + embeddings (copied into /tmp/w by caller)
import argparse
_ap=argparse.ArgumentParser(); _ap.add_argument('--scores',default='results/crop_scores.json'); _ap.add_argument('--embeds',default='results/crop_embeds.npz'); _a=_ap.parse_args()
z=np.load(_a.embeds); R=json.load(open(_a.scores))['rows']; L=list(z['labels']); IM=z['img']; TX=z['txt']; SC=float(z['scale']); BI=float(z['bias'])
PERS={"phone","keys","wallet","glasses","earbuds_case"}
CAT={"apple":"fruit","orange":"fruit","banana":"fruit","lemon":"fruit","blue_block":"block","green_block":"block","purple_block":"block","mug":"trash","can":"trash","marker":"trash","snack_box":"trash","card":"paper","notepad":"paper","cloth":"trash"}
dest={n:("bowl" if CAT.get(n,n)=="fruit" or n=="fruit" else "bin") for n in L if n not in PERS}
fp=defaultdict(list)
for r in R:
    if r["goal"]: fp[r["object"]].append((r["length"],r["width"]))
def prior(lab,tol=1.6):
    names=[lab] if lab in fp else [o for o,c in CAT.items() if c==lab]
    Ls=[x[0] for n in names for x in fp[n]]; Ws=[x[1] for n in names for x in fp[n]]
    return min(Ls)/tol,max(Ls)*tol,min(Ws)/tol,max(Ws)*tol
PR={l:prior(l) for l in L if l not in PERS}
kind=np.array(["extra" if r["object"]=="extra" else "personal" if r["personal"] else "touch" for r in R])
seeds=np.array([r["seed"] for r in R]); pidx=[L.index(p) for p in PERS]
GATE=np.array([[ (PR[l][0]<=r["length"]<=PR[l][1] and PR[l][2]<=r["width"]<=PR[l][3]) if l not in PERS else False for l in L] for r in R])
same=np.array([[bool(CAT.get(n) and (CAT.get(n)==CAT.get(l) or n==CAT.get(l) or l==CAT.get(n))) if n!=l else True for n in L] for l in L])  # same[l_idx][n_idx]
HERO=["apple","orange","banana","blue_block","green_block","purple_block"]
def logits(gamma,k,rng,pool_mask,c0=0.85):
    Z=SC*IM@TX.T+BI; enrolled=np.zeros(len(R),bool)
    if gamma>0 and k>0:
        for lab in HERO:
            ii=[i for i,r in enumerate(R) if r["object"]==lab and pool_mask[i]]
            pick=rng.choice(ii,size=min(k,len(ii)),replace=False); enrolled[pick]=True
            p=IM[pick].mean(0); p/=np.linalg.norm(p); Z[:,L.index(lab)]+=gamma*SC*np.maximum(0,IM@p-c0)
    return Z,enrolled
def run(S,tb,tn,m,ps,mask,perobj=None):
    c=Counter()
    for i in np.where(mask)[0]:
        s=S[i]; j=int(s.argmax()); pj=max(pidx,key=lambda q:s[q])
        if s[pj]>=ps: j=pj
        lab=L[j]; ok=False
        if lab not in PERS:
            sh=s[j]; comp=max(s[q] for q in range(len(L)) if not same[j][q])
            ok = sh>=(tb if dest[lab]=="bowl" else tn) and sh-comp>=m and GATE[i][j]
        r=R[i]
        if perobj is not None:
            perobj[r["object"]][1]+=1; perobj[r["object"]][0]+=bool(ok and (kind[i]!="touch" or dest[lab]==r["goal"]))
        if not ok: continue
        if kind[i]=="touch": c["ok" if dest[lab]==r["goal"] else "wrong"]+=1
        else: c[kind[i]]+=1
    return c
def soft(Z,T):
    z=Z/T; z=z-z.max(1,keepdims=True); S=np.exp(z); return S/S.sum(1,keepdims=True)
if __name__=="__main__":
    even=seeds%2==0; odd=~even
    grid=[(T,ps,tb,tn) for T in (2,3,4) for ps in (0.08,0.12) for tb in (0.2,0.3,0.4,0.5,0.6) for tn in (0.3,0.4,0.5,0.6,0.7) if tn>=tb]
    for gamma,k in [(0,0),(1,1),(1,3),(2,3),(1,5)]:
        res=[]
        for draw in range(3 if gamma>0 else 1):
            rng=np.random.default_rng(draw); Z,enr=logits(gamma,k,rng,even)
            tr=even&~enr; te=odd; best=None
            Sc={T:soft(Z,T) for T in (2,3,4)}
            for T,ps,tb,tn in grid:
                c=run(Sc[T],tb,tn,0,ps,tr)
                if not(c["personal"] or c["extra"] or c["wrong"]) and (best is None or c["ok"]>best[0]): best=(c["ok"],T,ps,tb,tn)
            if best is None: res.append(None); continue
            _,T,ps,tb,tn=best; po=defaultdict(lambda:[0,0]); h=run(Sc[T],tb,tn,0,ps,te,po)
            res.append((h,{o:po[o][0]/po[o][1] for o in ("apple","orange","banana","lemon")},best))
        print("gamma",gamma,"k",k)
        for x in res:
            if x is None: print("  no zero-leak setting"); continue
            h,po,b=x; print("  held-out odd: ok %d/%d pers %d extra %d wrong %d | apple %.2f orange %.2f banana %.2f lemon %.2f | T=%s ps=%s tb=%s tn=%s"%(h["ok"],int(((kind=="touch")&odd).sum()),h["personal"],h["extra"],h["wrong"],po["apple"],po["orange"],po["banana"],po["lemon"],*b[1:]))
