"""Query-separable 24-channel evidence construction."""
import torch
import torch.nn.functional as F
VIEWS = ("dense", "local", "crop64", "crop128")

def features(sa,sb,p,dino,candidates,auxiliary,size=48):
    k=len(sa);assert len(sb)==k
    if not k:return sa.new_zeros(2,0,24,size,size).float()
    up=lambda x:F.interpolate(x[None].float().contiguous(),(size,size),mode='bilinear',align_corners=False)[0]
    # Each candidate always uses one-channel interpolation, independent of K/order.
    p,dino=up(p)[0],up(dino)[0];endpoints=[]
    for suffix,other,sem,opp in [('a','b',sa,sb),('b','a',sb,sa)]:
        aux={v:up(auxiliary[v+'_'+suffix]).amax(0) for v in VIEWS}
        per=[]
        for c in range(k):
            own,opposite=up(sem[c:c+1])[0],up(opp[c:c+1])[0]
            smooth=F.avg_pool2d(F.pad(own[None,None],(2,2,2,2),mode='replicate'),5,stride=1)[0,0]
            terms=[own,own.clamp_min(1e-4).log()/5,opposite,own-opposite,smooth,own-smooth,p,dino]
            for v in VIEWS:
                a=up(candidates[v+'_'+suffix][c:c+1])[0];b=up(candidates[v+'_'+other][c:c+1])[0]
                terms.extend([20*a,20*(a-b),20*(a-aux[v]),torch.zeros_like(a)])
            per.append(torch.stack(terms))
        endpoints.append(torch.stack(per))
    x=torch.stack(endpoints);assert x.shape==(2,k,24,size,size) and torch.isfinite(x).all()
    return x
