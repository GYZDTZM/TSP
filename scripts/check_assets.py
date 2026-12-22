"""Verify checkpoint hashes and the exact patched external runtime."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tsp.pipeline import load_paths


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--paths',default='configs/paths.json');a=p.parse_args()
    paths=load_paths(ROOT,a.paths); errors=[]
    records=json.loads((ROOT/'weights/manifest.json').read_text())['weights']
    for r in records:
        path=paths['weights']/r['file']
        ok=path.is_file() and path.stat().st_size==r['bytes'] and sha(path)==r['sha256']
        print(('OK ' if ok else 'FAIL ')+r['file'],flush=True)
        if not ok:errors.append(r['file'])
    for rel,digest in json.loads((ROOT/'external/manifest.json').read_text())['files'].items():
        path=paths['seg2change']/rel
        if not path.is_file() or sha(path)!=digest: errors.append('external/'+rel)
    if errors:raise SystemExit('Asset verification failed: '+', '.join(errors))
    print('All final weights and external source hashes match.')


if __name__=='__main__':main()
