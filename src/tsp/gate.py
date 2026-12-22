"""Context arbitration, applied only on direct/verifier disagreements."""
import math
import torch
from torch import nn
import torch.nn.functional as F
FEATURES = 74

def logit(p):
    return torch.logit(p.float().clamp(1e-5,1-1e-5))


def endpoints(b,prob,tau,c):
    p=b['p'][0,0].float();s=b['sam'][0,c].float();r=prob[0,c].float()
    support=(p>=.02)&(s>=.05)
    base=(p>=.5)&(s>=.5);old=support&(r>=tau)
    zb=torch.minimum(logit(p),logit(s))
    zt=logit(r)-math.log(tau/(1-tau))
    zt=torch.where(support,zt,torch.full_like(zt,-20))
    zt=torch.where(old,zt.clamp_min(0),zt.clamp_max(-1e-7))
    # Preserve the original >= comparison even at exactly rounded boundaries.
    assert torch.equal(zb>=0,base)
    return base,old,zb,zt


def evidence(b,prob,tau,c):
    p=b['p'][0,0].float();s=b['sam'][0,c].float()
    _,_,zb,zt=endpoints(b,prob,tau,c);r=torch.sigmoid(zt)
    nl,nd=b['adapted_priors'][0].float();a=torch.minimum(p,s)
    average=lambda v:F.avg_pool2d(F.pad(v[None,None],(2,2,2,2),mode='replicate'),5,stride=1)[0,0]
    ap,ss,rr=average(p),average(s),average(r)
    terms=[p,s,r,nl,nd,logit(p)/6,logit(s)/6,zt/6,
           (nl-p).abs(),(nd-p).abs(),(nl-nd).abs(),a,p*s,p-s,ap,ss,rr,(p-ap).abs()]
    x=b['x'][0,:,c].float()
    context=torch.cat((x.mean(0),(x[0]-x[1]).abs()),0)[None]
    context=F.interpolate(context,p.shape,mode='bilinear',align_corners=False)[0]
    globals_=[p.mean(),s.mean(),r.mean(),p.std(unbiased=False),s.std(unbiased=False),nl.mean(),nd.mean(),(r-a).mean()]
    values=torch.cat((torch.stack(terms),context,torch.stack([v.expand_as(p) for v in globals_])))
    assert values.shape==(FEATURES,512,512) and torch.isfinite(values).all()
    return values.flatten(1).T.contiguous().half()


class EvidenceGate(nn.Module):
    def __init__(self,kind,mean=None,std=None):
        super().__init__();self.kind=kind
        self.register_buffer('mean',torch.zeros(FEATURES) if mean is None else mean.float().clone())
        self.register_buffer('std',torch.ones(FEATURES) if std is None else std.float().clamp_min(.02).clone())
        if kind=='linear':self.net=nn.Linear(14,1)
        else:self.net=nn.Sequential(nn.Linear(FEATURES,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        last=self.net if kind=='linear' else self.net[-1]
        nn.init.zeros_(last.weight);nn.init.constant_(last.bias,-1.)

    def forward(self,x):
        x=((x.float()-self.mean)/self.std).clamp(-8,8)
        return self.net(x[:,:14] if self.kind=='linear' else x).flatten()


@torch.inference_mode()
def gate_values(net,x,chunk=16384):
    if not len(x):return x.new_empty((0,),dtype=torch.float32)
    out=[]
    for j in range(0,len(x),chunk):
        v=x[j:j+chunk];n=len(v)
        if n<chunk:v=F.pad(v,(0,0,0,chunk-n))
        out.append(torch.sigmoid(net(v))[:n])
    return torch.cat(out)
