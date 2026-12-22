"""Fit a context gate on explicit labelled disagreement tensors (fit / validation).

Each tensor-only file must contain x[N,74], y[N], w[N], group[N], delta[N,3]
and base_counts[6,3]. Build these using tsp.training.gate_examples; see TRAINING.md.
Only fit x sets feature normalization. Threshold/epoch selection uses validation.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.gate import EvidenceGate,gate_values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,default=2026102717);a=p.parse_args()
    if a.fit.resolve()==a.validation.resolve():raise ValueError('Separate fit and validation data are required.')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(a.seed)
    def load(path):
        d={k:v.cuda() for k,v in torch.load(path,map_location='cpu',weights_only=True).items()}
        n=len(d['x'])
        if d['x'].shape!=(n,74) or d['delta'].shape!=(n,3) or d['base_counts'].shape!=(6,3):raise ValueError('Bad disagreement schema.')
        if any(not (d['group']==g).any() for g in range(6)):raise ValueError('All six supervision groups must be represented.')
        return d
    fit,val=load(a.fit),load(a.validation);n=len(fit['x'])
    summ=torch.zeros(74,device='cuda');sq=summ.clone()
    for j in range(0,n,262144):
        x=fit['x'][j:j+262144].float();summ+=x.sum(0);sq+=(x*x).sum(0)
    mean=summ/n;std=(sq/n-mean.square()).clamp_min(.0004).sqrt()
    net=EvidenceGate('context',mean,std).cuda();weights=fit['w'].clone().float()
    for g,w in enumerate([1/12]*4+[1/3]*2):
        ids=fit['group']==g;weights[ids]*=w*n/weights[ids].sum().clamp_min(1)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);best=-1
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf8')
    for epoch in range(a.epochs+1):
        losses=[];net.train()
        if epoch:
            order=torch.randperm(n,device='cuda')
            for j in range(0,n,32768):
                ids=order[j:j+32768];opt.zero_grad(set_to_none=True)
                loss=(F.binary_cross_entropy_with_logits(net(fit['x'][ids]),fit['y'][ids].float(),reduction='none')*weights[ids]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite gate loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        net.eval();g=gate_values(net,val['x']);candidates=[]
        for tau in (.2,.35,.5,.65,.8):
            c=val['base_counts'].clone().long()
            for group in range(6):c[group]+=val['delta'][(val['group']==group)&(g>=tau)].long().sum(0)
            tp,fp,fn=c.double().T;f1=2*tp/(2*tp+fp+fn).clamp_min(1)
            score=float((f1[:4].mean()+f1[4]+f1[5])/3)
            candidates.append({'tau':tau,'selection_score':score,'counts':c.cpu().tolist()})
        chosen=max(candidates,key=lambda r:(r['selection_score'],-abs(r['tau']-.5),-r['tau']))
        row={'epoch':epoch,'training_loss':float(np.mean(losses)) if losses else None,**chosen,'threshold_rows':candidates}
        (a.output/f'epoch_{epoch:03}.json').write_text(json.dumps(row,indent=2),encoding='utf8')
        torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch},a.output/'last.pt')
        if chosen['selection_score']>best:
            best=chosen['selection_score'];torch.save(net.state_dict(),a.output/'best_gate.pt')
            (a.output/'selection.json').write_text(json.dumps(row,indent=2),encoding='utf8')
        print(json.dumps({k:v for k,v in row.items() if k!='threshold_rows'}),flush=True)


if __name__=='__main__':main()
