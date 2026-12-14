import json,glob,sys,numpy as np,collections
D=sys.argv[1]
for st in ('s1_','s2_'):
  R=collections.defaultdict(list); n=0; ell=0
  for f in sorted(glob.glob(D+'/'+st+'*.to.json')):
    d=json.load(open(f))
    if not d['variants']: continue
    n+=1; ell+= d['cone']!='pyramidal'
    for k,v in d['variants'].items(): R[k].append(v)
  print(f'{st} scenes with worlds: {n} (elliptic {ell})')
  print(f"{'variant':20s} n  fin  rmed@33 rmed@100 solved@33 solved@100 worse@100 offmm rps")
  for k,vs in R.items():
    fin=[v for v in vs if v.get('100',{}).get('finite',True)]
    g=lambda s,q: np.nanmedian([v[s][q] for v in fin if s in v]) if fin else np.nan
    m=lambda s,q: np.nanmean([v[s][q] for v in fin if s in v]) if fin else np.nan
    print(f"{k:20s} {len(vs):2d} {len(fin):3d}  {g('33','ratio_median'):.3f}  {g('100','ratio_median'):.4f}   {m('33','solved'):.2f}      {m('100','solved'):.2f}      {m('100','worse'):.3f}   {np.nanmedian([v.get('offset_error_mm',np.nan) for v in fin]):.2f} {vs[0].get('rollouts_per_step')}")
