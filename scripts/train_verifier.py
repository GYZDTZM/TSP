"""Fine-tune the final verifier on explicit cached evidence and labelled training splits.

This is a portable continuation utility, not a claim of historical from-scratch replay.
It never modifies weights/ or the released context gate; a changed verifier needs gate recalibration.
"""
from pathlib import Path
import argparse
import json
import random
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.verifier import RecurrentVerifier
from tsp.pipeline import FIELDS
from tsp.training import DOMAINS,DOMAIN_WEIGHTS,components,objective


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--init',type=Path,default=ROOT/'weights/verifier.pt')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=2026102721)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available():raise RuntimeError('Training requires CUDA.')
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    spec=json.loads(a.manifest.read_text(encoding='utf8'));base=a.manifest.resolve().parent
    if any(r['split'] not in ('fit','validation') or r['domain'] not in DOMAINS for r in spec['records']):
        raise ValueError('Use only SOURCE/LEVIR/DSIFN fit and validation records; no test records.')
    if {r['path'] for r in spec['records'] if r['split']=='fit'} & {r['path'] for r in spec['records'] if r['split']=='validation'}:
        raise ValueError('Fit/validation evidence paths overlap.')
    data={s:{d:[torch.load(base/r['path'],map_location='cpu',weights_only=True) for r in spec['records'] if r['split']==s and r['domain']==d] for d in DOMAINS} for s in ('fit','validation')}
    if any(not v for groups in data.values() for v in groups.values()):raise ValueError('Every domain needs fit and validation data.')
    def batch(values,epoch=0,step=0,domain='SOURCE',augment=False):
        rng=random.Random(a.seed+epoch*10000019+step*101+DOMAINS.index(domain)*1009)
        converted=[]
        for item in values:
            v={k:item[k] for k in (*FIELDS,'gt',*(('manual',) if domain=='SOURCE' else ()))}
            if augment:
                n,flip=rng.randrange(4),rng.random()<.5
                v={k:torch.rot90(t,n,(-2,-1)) for k,t in v.items()}
                if flip:v={k:t.flip(-1) for k,t in v.items()}
            converted.append(v)
        return {k:torch.cat([v[k] for v in converted],0).cuda() for k in converted[0]}
    net=RecurrentVerifier().cuda();net.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    config={**vars(a),'manifest_content':spec,'purpose':'continuation from final verifier; frozen feature encoders'}
    (a.output/'config.json').write_text(json.dumps(config,default=str,indent=2),encoding='utf8')
    best=float('inf')
    for epoch in range(a.epochs+1):
        losses=[]
        if epoch:
            net.train();rng=np.random.default_rng(a.seed+epoch*100003)
            orders={d:rng.permutation(len(data['fit'][d])) for d in DOMAINS}
            for j in range(0,len(orders['SOURCE']),4):
                opt.zero_grad(set_to_none=True);value=0
                for d,w in zip(DOMAINS,DOMAIN_WEIGHTS):
                    ids=orders[d][j:j+4] if d=='SOURCE' else orders[d][np.arange(j,j+4)%len(orders[d])]
                    b=batch([data['fit'][d][i] for i in ids],epoch,j,d,True)
                    with torch.autocast('cuda',dtype=torch.float16):prob=net(b)['probability']
                    loss=w*objective(components(prob,b,d),d)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                    scaler.scale(loss).backward();value+=float(loss.detach())
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                scaler.step(opt);scaler.update();losses.append(value)
        net.eval();scores={}
        with torch.inference_mode():
            for d in DOMAINS:
                total={}
                for j in range(0,len(data['validation'][d]),4):
                    b=batch(data['validation'][d][j:j+4],domain=d)
                    with torch.autocast('cuda',dtype=torch.float16):prob=net(b)['probability']
                    for key,(s,n) in components(prob,b,d).items():
                        if key not in total:total[key]=[torch.zeros_like(s,dtype=torch.float64),torch.zeros_like(n,dtype=torch.float64)]
                        total[key][0]+=s;total[key][1]+=n
                scores[d]=float(objective(total,d))
        score=sum(w*scores[d] for d,w in zip(DOMAINS,DOMAIN_WEIGHTS))
        row={'epoch':epoch,'training_loss':float(np.mean(losses)) if losses else None,'validation_loss':score,'domain_losses':scores}
        (a.output/f'epoch_{epoch:03}.json').write_text(json.dumps(row,indent=2),encoding='utf8')
        torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch},a.output/'last.pt')
        if score<best:
            best=score;torch.save(net.state_dict(),a.output/'best_verifier.pt')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
