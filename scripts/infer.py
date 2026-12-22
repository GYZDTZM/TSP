"""Run final TSP on image pairs or saved evidence; save independent query masks."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tsp.pipeline import TSP, load_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-a', type=Path); p.add_argument('--image-b', type=Path)
    p.add_argument('--queries', type=Path)
    p.add_argument('--evidence', type=Path, help='Trusted tensor-only .pt evidence; bypass foundation models')
    p.add_argument('--paths', default='configs/paths.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--save-evidence', action='store_true')
    a = p.parse_args()
    if not a.evidence and not all((a.image_a,a.image_b,a.queries)):
        p.error('Supply --evidence or --image-a, --image-b and --queries.')
    if a.evidence and (a.image_a or a.image_b):
        p.error('--evidence and raw image inputs are mutually exclusive.')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config = json.loads((ROOT/'configs/final.json').read_text(encoding='utf8'))
    paths = load_paths(ROOT,a.paths)
    spec = json.loads(a.queries.read_text(encoding='utf8')) if a.queries else None
    start = time.perf_counter()
    manifest = {'model_id':config['model_id'],'configuration':config,'command':sys.argv,
                'GT_read':False,'status':'running'}
    write = lambda: (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    write()
    try:
        if a.evidence:
            b = torch.load(a.evidence, map_location='cpu', weights_only=True)
        else:
            from tsp.frontend import ImageEvidence
            b = ImageEvidence(paths['weights'],paths['seg2change'],a.device)([a.image_a,a.image_b],spec)
        q = b['sam'].shape[1]
        ids = [v['id'] for v in spec['queries']] if spec else [f'query_{i:02}' for i in range(q)]
        if len(ids)!=q:
            raise ValueError('Query specification and evidence channel count differ.')
        if a.save_evidence:
            torch.save({k:v.cpu() for k,v in b.items()},a.output/'evidence.pt')
        result = TSP(paths['weights'],config,a.device)(b)
        arrays = {k:v.cpu().numpy() for k,v in result.items()}
        np.savez_compressed(a.output/'prediction.npz',**arrays)
        for i, mask in enumerate(arrays['query']):
            Image.fromarray(mask.astype(np.uint8)*255).save(a.output/f'query_{i:02}.png')
        manifest.update(status='completed',query_ids=ids,queries=spec,
            seconds=time.perf_counter()-start,format='Unpacked arrays: query [Q,512,512]; no argmax across queries',
            accepted_rounds=[1,2],gate_nan_means='Direct and verifier agree; no arbitration needed',
            output_sha256=hashlib.sha256((a.output/'prediction.npz').read_bytes()).hexdigest())
        write()
        print(f'Saved {q} query masks to {a.output}',flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        write()
        raise


if __name__=='__main__': main()
