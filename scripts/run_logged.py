"""Execute an experiment with immutable command, source hashes, logs and exit status."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Missing command")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    source_snapshots = {}
    for value in command:
        candidate = Path(value)
        if candidate.is_file() and candidate.suffix in (".py", ".json", ".md", ".txt"):
            source_hashes[str(candidate.resolve())] = hashlib.sha256(candidate.read_bytes()).hexdigest()
            snapshot=args.output_dir/'sources'/(source_hashes[str(candidate.resolve())][:12]+'_'+candidate.name)
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(candidate,snapshot)
            source_snapshots[str(candidate.resolve())]=str(snapshot.resolve())
    record = {
        "started_at": now(), "status": "running", "command": command,
        "windows_command_line": subprocess.list2cmdline(command), "cwd": str(Path.cwd()),
        "launcher_python": sys.executable, "platform": platform.platform(),
        "source_sha256": source_hashes,
        "source_snapshots": source_snapshots,
    }
    record_path = args.output_dir / "run.json"
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    started = time.perf_counter()
    try:
        with (args.output_dir / "stdout.log").open("w", encoding="utf-8") as stdout, \
                (args.output_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            record["pid"] = process.pid
            record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Started PID {process.pid}; logs: {args.output_dir.resolve()}", flush=True)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        record.update(status="completed" if code == 0 else "failed", exit_code=code)
    except BaseException as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record.update(ended_at=now(), elapsed_seconds=time.perf_counter() - started)
        record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exit {code}; elapsed {record['elapsed_seconds']:.1f}s", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
