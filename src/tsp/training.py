"""Final-method losses and labelled disagreement examples, independent of archives."""
import torch
import torch.nn.functional as F
from .gate import endpoints, evidence
KNOWN = (0,1,2,5)
HELD = (3,4)
DOMAINS = ('SOURCE','LEVIR','DSIFN')
DOMAIN_WEIGHTS = (.5,.25,.25)


def parts(prob,target,positive,negative):
    err=F.binary_cross_entropy(prob.clamp(1e-6,1-1e-6),target.float(),reduction='none')
    return torch.stack([(err*m).sum((0,2,3)) for m in (positive,negative)]), torch.stack([m.sum((0,2,3)) for m in (positive,negative)])


def balanced(sums,counts):
    active=counts>0
    return (sums[active]/counts[active]).mean() if active.any() else sums.sum()*0


def components(prob,b,domain):
    support=(b['p']>=.02)&(b['sam'].float()>=.05)
    gt=b['gt'][:,None].expand_as(support)
    if domain!='SOURCE':
        return {'binary':parts(prob,gt,support&gt,support&~gt)}
    y=b['manual'].bool();known=support[:,KNOWN]
    positive=support&gt&(b['sam'].float()>=.5);negative=support&~gt
    return {'manual':parts(prob[:,KNOWN],y,known&y,known&~y),
            'teacher_held2':parts(prob[:,HELD],gt[:,HELD],positive[:,HELD],negative[:,HELD])}


def objective(comp,domain):
    return .75*balanced(*comp['manual'])+.25*balanced(*comp['teacher_held2']) if domain=='SOURCE' else balanced(*comp['binary'])


@torch.inference_mode()
def gate_examples(verifier,b,domain,tau=.65):
    """Full disagreement examples. Caller handles fit-only sampling and group weighting.

    SOURCE requires manual [1,4,512,512] masks in KNOWN order; binary domains
    require gt [1,512,512]. Returned delta updates TP/FP/FN for gate-selected pixels.
    """
    prob=verifier(b)['probability'];result=[]
    queries=KNOWN if domain=='SOURCE' else (0,)
    for j,q in enumerate(queries):
        gt=b['manual'][0,j].bool() if domain=='SOURCE' else b['gt'][0].bool()
        base,verified,_,_=endpoints(b,prob,tau,q)
        ids=torch.where((base!=verified).flatten())[0]
        bb,tt,yy=base.flatten()[ids],verified.flatten()[ids],gt.flatten()[ids]
        delta=tt.to(torch.int8)-bb.to(torch.int8)
        base_counts=torch.stack(((base&gt).sum(),(base&~gt).sum(),(~base&gt).sum()))
        result.append(dict(x=evidence(b,prob,tau,q)[ids],y=(tt==yy).float(),
            group=j if domain=='SOURCE' else (4 if domain=='LEVIR' else 5),
            delta=torch.stack((delta*yy,delta*(~yy),-delta*yy),1),base_counts=base_counts,indices=ids))
    return result
