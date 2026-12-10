"""Download committed experiment outputs, including the weights of paused runs."""
import argparse
import re
from pathlib import Path, PurePosixPath

import modal


def fetch(run_id, out):
    if run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run ID")
    volume = modal.Volume.from_name("xiaohua-zh25-v1")
    remote = PurePosixPath("runs", run_id) if run_id else PurePosixPath("run")
    entries = {PurePosixPath(e.path.lstrip("/")): e.size for e in volume.listdir("/" + str(remote))}
    files = [p for p in entries if p.suffix in {".pt", ".json", ".jsonl"}]
    history = remote / "weights"
    if history in entries:
        for e in volume.listdir("/" + str(history)):
            p = PurePosixPath(e.path.lstrip("/"))
            if p.suffix == ".pt":
                files.append(p)
                entries[p] = e.size
    if not files:
        raise RuntimeError("No committed experiment output found")
    out.mkdir(parents=True, exist_ok=True)
    for src in files + [PurePosixPath("corpus", f) for f in ("manifest.json", "curation.json")]:
        path = out / (src.relative_to(remote) if src.is_relative_to(remote) else src.name)
        if src.parent == history and path.exists() and path.stat().st_size == entries[src]:
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            size = volume.read_file_into_fileobj("/" + str(src), f)
        if not size or (src.parent == history and size != entries[src]):
            raise IOError(f"Incomplete download of {src}")
        tmp.replace(path)
        print(path, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    fetch(args.run_id, args.out or Path(__file__).resolve().parent / "runs" / (args.run_id or "b300"))
