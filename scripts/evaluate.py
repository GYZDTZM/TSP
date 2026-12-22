"""Evaluate saved query masks against explicit query GT; never infer semantic GT from binary labels."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.metrics import counts,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.manifest.read_text(encoding='utf8'));root=a.manifest.resolve().parent
    if a.output.exists():raise FileExistsError(a.output)
    total=None;rows=[]
    if not spec['samples']:raise ValueError('No evaluation samples.')
    q=len(spec['query_ids'])
    for sample in spec['samples']:
        with np.load(root/sample['prediction'],allow_pickle=False) as z:pred=z['query']
        with np.load(root/sample['ground_truth'],allow_pickle=False) as z:
            target=z['query'];valid=z['valid'] if 'valid' in z else None
        if pred.shape[0]!=q:raise ValueError('Query count mismatch; semantic GT must match query_ids order.')
        c=counts(pred,target,valid);total=c if total is None else total+c
        rows.append({'id':sample['id'],'counts':c.tolist()})
    result={'dataset':spec['dataset'],'split':spec['split'],'query_ids':spec['query_ids'],
            'samples':len(rows),'per_image':rows,**summarize(total)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_image','per_query')},indent=2))


if __name__=='__main__':main()
