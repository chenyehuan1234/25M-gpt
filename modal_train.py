import json
import re
import time
from pathlib import Path

import modal

app = modal.App("xiaohua-zh25")
# Keep the hard timeout inside the remaining single-card budget after the pilot.
MAX_SECONDS = 3900
vol = modal.Volume.from_name("xiaohua-zh25-v1", create_if_missing=True)
image = modal.Image.from_registry("nvcr.io/nvidia/pytorch:26.02-py3").entrypoint([]).env({
    "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2"
})


@app.function(image=image, timeout=300)
def check_image():
    import torch
    print(torch.__version__, torch.version.cuda)
    assert tuple(map(int, torch.version.cuda.split("."))) >= (13, 1)


@app.function(image=image.add_local_python_source("model", "train"), gpu="B300", cpu=2, memory=8192,
              volumes={"/store": vol}, timeout=MAX_SECONDS, retries=0, single_use_containers=True,
              max_containers=1)
def fit(seconds: int, latest_end: float, run_id: str = ""):
    started = time.time()
    import train
    output = Path("/store/runs") / run_id if run_id else Path("/store/run")
    output.mkdir(exist_ok=True, parents=True)
    if (output / "started.json").exists():
        raise RuntimeError("A run already started in this volume. Inspect its checkpoints before allocating more time.")
    (output / "started.json").write_text(json.dumps({"start": started, "stop_by": latest_end}))
    vol.commit()
    deadline = min(latest_end, started + seconds) - 25
    if deadline - time.time() < 90:
        raise RuntimeError("Insufficient time left in this allocation.")
    train.run(Path("/store/corpus"), output, deadline, commit=vol.commit)


@app.local_entrypoint()
def main(check: bool = False, seconds: int = MAX_SECONDS, run_id: str = ""):
    if check:
        check_image.remote()
        return
    if not 120 <= seconds <= MAX_SECONDS:
        raise ValueError(f"seconds must be 120..{MAX_SECONDS}")
    if run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Choose a run ID of 1..64 letters, digits, hyphens or underscores")
    files = {e.path for e in vol.listdir("/corpus")}
    if not all(any(p.endswith(name) for p in files) for name in ("manifest.json", "curation.json")):
        raise RuntimeError("Finish CPU preparation with modal_data.py first.")
    remote = f"runs/{run_id}" if run_id else "run"
    roots = {e.path.strip("/") for e in vol.listdir("/")}
    existing = ({e.path.strip("/") for e in vol.listdir("/runs")} if run_id and "runs" in roots else roots)
    if remote in existing:
        raise RuntimeError("This experiment already has a run directory.")
    fit.remote(seconds, time.time() + seconds + 50, run_id)
