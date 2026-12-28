"""How the candidates and the final list of the unseen-objects test were made (Dec 28 2026). A RECORD: the list is frozen in configs/unseen_objects.yaml, there is no need to run
this again. Three steps, each a function: measure (sizes and resting poses of all 1030 + 78 scans), candidates (by shape only, near-duplicates thinned out), then
scripts/unseen_select.py, then freeze (100 test objects, the rest dev; the same product family never in both). Needs trimesh and both scan repositories under /tmp (paths below).
"""
import sys

MEASURE = r'''
import trimesh,numpy as np,json,sys
from multiprocessing import Pool
from pathlib import Path
R=Path('/tmp/gso/models')
def one(n):
    try:
        v=[]
        for l in open(R/n/'model.obj'):
            if l.startswith('v '): v.append(l.split()[1:4])
        v=np.array(v,float); h=trimesh.convex.convex_hull(v)
        T,p=trimesh.poses.compute_stable_poses(h,n_samples=1,threshold=0.05)
        out=[]
        for t,q in list(zip(T,p))[:4]:
            w=trimesh.transform_points(h.vertices,t); H=float(np.ptp(w[:,2]))
            hull=trimesh.convex.hull_points(w[:,:2]) if False else w[:,:2]
            a=np.radians(np.arange(0,180,3)); e=np.ptp(hull@np.array([np.cos(a),np.sin(a)]),axis=0); i=int(e.argmin())
            out.append(dict(p=float(q),h=H,w=float(e[i]),l=float(np.ptp(hull@np.array([-np.sin(a[i]),np.cos(a[i])]))),T=np.round(t,6).tolist()))
        return n,dict(vol=float(h.volume),poses=out)
    except Exception as x: return n,str(x)
if __name__=='__main__':
    with Pool(2) as P: r=dict(P.imap_unordered(one,sorted(p.name for p in R.iterdir()),8))
    json.dump(r,open('/tmp/dims.json','w'))
    bad=[k for k,v in r.items() if isinstance(v,str)]; print(len(r),'bad',bad[:3],len(bad))
    fit=[(k,v['poses'][0]) for k,v in r.items() if not isinstance(v,str) and v['poses'] and v['poses'][0]['w']<=.072]
    print('fits in most likely pose',len(fit)); any_=[k for k,v in r.items() if not isinstance(v,str) and any(q['w']<=.072 for q in v['poses'])]; print('fits in some pose',len(any_))
    import collections
    H=np.array([q['h'] for _,q in fit]); W=np.array([q['w'] for _,q in fit]); L=np.array([q['l'] for _,q in fit])
    print('height <1.5cm',(H<.015).sum(),'<3cm',(H<.03).sum(),'length<4cm',(L<.04).sum(),'<6cm',(L<.06).sum(),'length>25cm',(L>.25).sum())
    print(sorted(k for k,_ in fit))
'''

CANDIDATES = r'''
"""Candidates: every GSO + YCB object in one resting pose, classed by shape; near-duplicates thinned by farthest-point sampling."""
import json,re,numpy as np,trimesh
from pathlib import Path
rng=np.random.default_rng(20261228)
G=json.load(open('/tmp/dims.json')); Y=json.load(open('/tmp/dims_ycb.json')); M=json.load(open('/tmp/ycb/scripts/ycb_mass.json'))
SEEN={'apple','banana','orange','lemon','mug','large_marker','tomato_soup_can','pudding_box'}         # used elsewhere in the project
BAD={'a_colored_wood_blocks','a_marbles','chain','a_toy_airplane','b_marbles'}                               # several loose parts in one scan
def feat(q,vol):
    l,w,h=sorted([q['l'],q['w']],reverse=True)+[q['h']]
    return l,w,h,vol/max(l*w*h,1e-9)
def cls(l,w,h,f):
    if h<.02: return 'thin'
    if max(l,w,h)<.055: return 'small'
    if w>.072: return 'one_spot'                       # as a whole wider than the gripper opens
    if f>.86: return 'box'
    if (f>.45 and (l/w<1.18 or h/w<1.18 and h/w>.85) and .5<f<.83): return 'round'
    return 'irregular'
C=[]
for src,D in (('gso',G),('ycb',Y)):
    for n,v in D.items():
        if isinstance(v,str) or n in SEEN or n in BAD: continue
        P=v['poses']
        if not P:                                        # a ball: any pose
            f=Path('/tmp/ycb/ycb')/n/'textured.obj' if src=='ycb' else Path('/tmp/gso/models')/n/'model.obj'; vv=np.array([x.split()[1:4] for x in open(f) if x.startswith('v ')],float); T=np.eye(4); T[:3,3]=[-vv[:,0].mean(),-vv[:,1].mean(),-vv[:,2].min()]
            e=np.ptp(vv,axis=0); P=[dict(p=1.,h=e[2],w=min(e[:2]),l=max(e[:2]),T=T.tolist())]
        p=np.array([q['p'] for q in P]); q=P[rng.choice(len(P),p=p/p.sum())]
        scale=1.0; l,w,h,f=feat(q,v['vol'])
        if src=='gso' and rng.random()<.35 and max(l,w,h)>.08: scale=float(rng.uniform(.03,.06)/max(l,w,h))      # a third of the scans as miniatures: small irregular things are rare at real size
        l,w,h=l*scale,w*scale,h*scale
        if max(l,w)>.35 or h>.18 or h<.006 or min(l,w)>.20: continue
        vol=v['vol']*scale**3; mass=M.get(n) if src=='ycb' else float(np.clip(vol*450,.008,.5))
        if mass>.7: continue
        C.append(dict(name=n,src=src,scale=round(scale,4),l=l,w=w,h=h,fill=f,mass=round(mass,4),cls=cls(l,w,h,f),T=q['T'],vol=vol))
import collections; print(len(C),collections.Counter(c['cls'] for c in C),collections.Counter((c['cls'],c['src']) for c in C))
def fam(c): 
    n=c['name']; s=re.split(r'[_ ]',n)[0].lower()
    return 'shoe' if re.search(r'ASICS|Shoe|adidas|Reebok|Crazy|Sandal|Boot|Pump|Flip|Sneak|adiZero|Samba|Superstar|Oxford|Moc|Chukka|GEL|Sperry|Razer|FYW|TERREX|Predito|Ultra?boost|DUET|Hilaria|Rayna|Leather|Womens|Mens',n) else s
MUST={'fork','scissors','adjustable_wrench','sponge','flat_screwdriver','hammer','large_clamp','padlock','strawberry','golf_ball','plum','sugar_box','dice','pear','spatula'}      # ordinary things that must be in the test
quota=dict(thin=44,small=44,round=36,box=30,irregular=44,one_spot=90)
out=[]
for k,nq in quota.items():
    A=[c for c in C if c['cls']==k]; X=np.array([[np.log(c['l']),np.log(c['w']),np.log(c['h']),1.5*c['fill']] for c in A]); X=(X-X.mean(0))/(X.std(0)+1e-9)
    S=[i for i,c in enumerate(A) if c['name'] in MUST] or [int(rng.integers(len(A)))]; F=collections.Counter(fam(A[i]) for i in S); d=np.min([np.linalg.norm(X-X[i],axis=1) for i in S],axis=0)
    while len(S)<min(nq,len(A)):
        o=np.argsort(-(d+rng.uniform(0,.3,len(d)))); i=next((i for i in o if i not in S and F[fam(A[i])]<2),None)
        if i is None: i=next((i for i in o if i not in S),None)
        S.append(int(i)); F[fam(A[i])]+=1; d=np.minimum(d,np.linalg.norm(X-X[i],axis=1))
    out+=[A[i] for i in S]
    print(k,[f"{A[i]['name'][:26]}{'*' if A[i]['scale']<1 else ''}" for i in S])
json.dump(out,open('/tmp/un/cand.json','w'))
'''

FREEZE = r'''
import json,re,numpy as np,collections,yaml
exec(open('/tmp/un/cand.py').read().split("quota=dict(")[0].split("C=[]")[0]); src=open('/tmp/un/cand.py').read(); exec(src[src.index('def fam(c)'):src.index('MUST=')])
R=[json.loads(l) for l in open('/tmp/un/all.jsonl')]; R=[r for r in R if r['ok']]; rng=np.random.default_rng(1228)
want=dict(thin=17,small=17,round=17,box=16,irregular=17,one_spot=16); out=[]; used=set()
def short(n,s):
    w=[x for x in re.split(r'[_\W]+',re.sub(r'[^\x00-\x7f]','e',n)) if x]; w=[x for x in w if not re.fullmatch(r'(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9]{9,}',x)][:4]; k='_'.join(w).lower()+('_mini' if s<1 else ''); b=k; i=2
    while b in used: b=f'{k}_{i}'; i+=1
    used.add(b); return b
for k,n in want.items():
    A=[r for r in R if r['shape_class']==k]; F=collections.defaultdict(list)
    for r in A: F[fam(r)].append(r)
    keys=list(F); rng.shuffle(keys); test=[];dev=[]
    for f in keys: (test if len(test)<n else dev).extend(F[f])
    dev+=test[n:]; test=test[:n]
    for sp,L in (('test',test),('dev',dev)):
        for r in L: out.append(dict(name=short(r['name'],r['scale']),split=sp,shape_class=k,src=r['src'],source_name=r['name'],scale=r['scale'],mass=r['mass'],size=[round(v,5) for v in r['size']],
            rest_quat=[round(v,6) for v in r['rest_quat']],rest_shift=[round(v,6) for v in r['rest_shift']],hull_share=[round(v,5) for v in r['hull_share']]))
head="""# The unseen-objects test (diverse picking, step 1, Dec 28 2026). Made by scripts/unseen_select.py; do not edit by hand and never drop an object because a method fails on it.
#   split   test = 100 objects, only for final numbers: never tune on them, never record a demo with them.   dev = free to look at and tune on.
#   shape_class   thin < 2 cm high | small < 5.5 cm in every direction | round | box | irregular | one_spot = wider than the gripper opens (8 cm), but it fits somewhere
#   scale < 1     a scan shrunk to 3-6 cm (names end in _mini): small irregular things are rare among the scans
#   size          half length, half width, half height at rest (m)      mass (kg): weighed for ycb, estimated from the volume for gso
# A free-floating copy of the gripper found at least two grasps from above for every object, each still good 4-5 mm and 5 degrees off: 100% is possible in principle.
# Scans: Google Scanned Objects (CC BY 4.0, via github.com/kevinzakka/mujoco_scanned_objects) and the YCB set (CC BY 4.0, via github.com/elpis-lab/ycb_dataset).
"""
with open('configs/unseen_objects.yaml','w') as f:
    f.write(head+'objects:\n')
    for o in out: f.write('  - '+json.dumps(o)+'\n')
print(collections.Counter((o['split'],o['shape_class']) for o in out)); assert len(yaml.safe_load(open('configs/unseen_objects.yaml'))['objects'])==len(out)==len(R)==len({o['name'] for o in out})
print([o['name'] for o in out if o['split']=='test'])
json.dump({r['name']:r['good'] for r in R},open('/tmp/un/oracle.json','w'))
'''

if __name__ == "__main__":
    exec(compile({"measure": MEASURE, "candidates": CANDIDATES, "freeze": FREEZE}[sys.argv[1]], sys.argv[1], "exec"))      # noqa: S102
