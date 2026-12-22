"""Build fit/validation disagreement examples from the explicit training manifest."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.verifier import RecurrentVerifier
from tsp.training import gate_examples,DOMAINS
from tsp.pipeline import FIELDS


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--verifier',type=Path,default=ROOT/'weights/verifier.pt')
    p.add_argument('--tau',type=float,default=.65)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    records=json.loads(a.manifest.read_text(encoding='utf8'))['records'];base=a.manifest.resolve().parent
    if any(r['split'] not in ('fit','validation') or r['domain'] not in DOMAINS for r in records):
        raise ValueError('Only explicitly labelled fit/validation records are accepted.')
    groups={s:[r for r in records if r['split']==s] for s in ('fit','validation')}
    if {r['path'] for r in groups['fit']} & {r['path'] for r in groups['validation']}:raise ValueError('Split paths overlap.')
    model=RecurrentVerifier().cuda().eval()
    model.load_state_dict(torch.load(a.verifier,map_location='cpu',weights_only=True))
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf8')
    for split,entries in groups.items():
        store={k:[] for k in ('x','y','w','group','delta')};counts=torch.zeros(6,3,dtype=torch.long)
        for i,r in enumerate(entries):
            raw=torch.load(base/r['path'],map_location='cpu',weights_only=True)
            b={k:raw[k].cuda() for k in (*FIELDS,'gt',*(('manual',) if r['domain']=='SOURCE' else ()))}
            for case in gate_examples(model,b,r['domain'],a.tau):
                g=case['group'];counts[g]+=case['base_counts'].cpu();n=len(case['x'])
                if not n:continue
                ids=np.arange(n)
                if split=='fit' and n>2048:
                    q=(0,1,2,5)[g] if g<4 else 0
                    ids=np.random.default_rng(2026102717+i*31+q).choice(n,2048,replace=False)
                ids=torch.as_tensor(ids,device='cuda');m=len(ids)
                for k in ('x','y','delta'):store[k].append(case[k][ids].cpu())
                store['w'].append(torch.full((m,),n/m));store['group'].append(torch.full((m,),g,dtype=torch.long))
            if i%32==0:print(split,i+1,'/',len(entries),flush=True)
        if not store['x']:raise ValueError(f'No disagreement examples in {split}')
        torch.save({k:torch.cat(v) for k,v in store.items()}|{'base_counts':counts},a.output/f'{split}.pt')


if __name__=='__main__':main()
