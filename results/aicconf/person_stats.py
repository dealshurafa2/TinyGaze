import json,re,sys,numpy as np
from scipy.stats import wilcoxon
nb=json.load(open(sys.argv[1]))
pat=re.compile(r'calib (\w+) seed (\d) fold (\d+): k0 ([\d.]+) \| offset k9 ([\d.]+) \| affine k9 ([\d.]+) \| head k9 ([\d.]+)')
def grab(cell,v):
    outs=''.join(''.join(o.get('text','')) for o in nb['cells'][cell].get('outputs',[]))
    A=np.zeros((3,15,2))
    for m in pat.finditer(outs):
        if m.group(1)!=v: continue
        s,f=int(m.group(2)),int(m.group(3)); A[s,f]=[float(m.group(4)),float(m.group(7))]
    return A.mean(0)  # per person: [k0, head k9]
m0=grab(14,'m0_fp32'); m1=grab(14,'m1_fp32'); m2=grab(25,'m0_int8'); m1q=grab(14,'m1_int8')
P={'M0k0':m0[:,0],'M0k9':m0[:,1],'M1k0':m1[:,0],'M1k9':m1[:,1],'M2k0':m2[:,0],'M2k9':m2[:,1],'M1q_k9':m1q[:,1]}
print('per person'); 
for k,v in P.items(): print(k,np.round(v,2).tolist(), round(v.mean(),3))
rng=np.random.default_rng(0)
def comp(a,b):
    d=P[a]-P[b]; idx=rng.integers(0,15,(20000,15)); bm=d[idx].mean(1)
    p=wilcoxon(P[a],P[b]).pvalue; pa=wilcoxon(P[a],P[b],method="approx").pvalue; pa2=wilcoxon(P[a],P[b],method="approx",correction=True).pvalue
    print(f'{a} vs {b}: mean {d.mean():+.2f} CI [{np.percentile(bm,2.5):.2f},{np.percentile(bm,97.5):.2f}] wins {(d<0).sum()}/15 p_exact={p:.4g} p_normal={pa:.3f} p_normal_cc={pa2:.3f}')
for a,b in [('M2k9','M0k0'),('M2k9','M2k0'),('M2k0','M0k0'),('M2k9','M1k0'),('M2k9','M0k9'),('M2k9','M1k9'),('M0k9','M0k0'),('M1k9','M1k0')]: comp(a,b)
# H1 relative reduction bootstrap (ratio of means)
idx=rng.integers(0,15,(20000,15))
r=1-P['M2k9'][idx].mean(1)/P['M0k0'][idx].mean(1)
print('H1 rel',1-P['M2k9'].mean()/P['M0k0'].mean(), np.percentile(r,[2.5,97.5]))
mask=np.arange(15)!=3
print('H1 without p03',1-P['M2k9'][mask].mean()/P['M0k0'][mask].mean())
