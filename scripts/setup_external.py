"""Fetch the pinned external repository and apply the recorded runtime patch."""
from pathlib import Path
import json
import subprocess
ROOT=Path(__file__).resolve().parents[1]


def main():
    spec=json.loads((ROOT/'external/manifest.json').read_text())
    dest=ROOT/'external/Seg2Change'
    if dest.exists():
        raise SystemExit('External directory already exists. Run scripts/check_assets.py to verify it.')
    subprocess.run(['git','clone','--no-checkout',spec['repository'],str(dest)],check=True)
    subprocess.run(['git','-C',str(dest),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(dest),'checkout','--detach',spec['commit']],check=True)
    subprocess.run(['git','-C',str(dest),'apply','--check',str(ROOT/spec['patch'])],check=True)
    subprocess.run(['git','-C',str(dest),'apply',str(ROOT/spec['patch'])],check=True)
    print('Pinned external runtime is ready. Install the separately licensed weights next.')


if __name__=='__main__':main()
