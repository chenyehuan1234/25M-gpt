"""Time-budgeted single-GPU training on a GPU-resident, pretokenized corpus."""
import argparse
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import GPT


class Corpus:
    def __init__(self, path):
        self.pt = {}
        self.sft = {}
        self.offset = torch.arange(385, device="cuda")
        for split in ("train", "val"):
            self.pt[split] = self.load(path / f"pt-{split}.bin")
            self.sft[split] = {}
            for length in (128, 256, 384):
                data = self.load(path / f"sft-{split}-{length}.bin")
                if data.numel():
                    data = data.view(-1, length + 1)
                    exclusions = path / f"sft-{split}-{length}-exclude.npy"
                    if exclusions.exists():
                        keep = np.ones(len(data), dtype=bool)
                        keep[np.load(exclusions)] = False
                        data = data[torch.as_tensor(np.flatnonzero(keep), device="cuda")]
                    if len(data):
                        self.sft[split][length] = data
            if self.pt[split].numel() < 385 or not self.sft[split]:
                raise ValueError(f"Empty or incomplete {split} split")

    @staticmethod
    def load(path):
        return torch.from_numpy(np.fromfile(path, dtype="<i2")).to("cuda")

    def batch(self, stage, split, tokens, rng, generator=None):
        if stage == "pt":
            data = self.pt[split]
            length = 384
            idx = torch.randint(data.numel() - length, (max(1, tokens // length), 1),
                                device="cuda", generator=generator)
            seq = data[idx + self.offset].long()
            return seq[:, :-1], seq[:, 1:]
        buckets = self.sft[split]
        # Sampling by padded tokens offsets the inverse-length batch size.
        length = rng.choices(list(buckets), weights=[n * len(v) for n, v in buckets.items()])[0]
        data = buckets[length]
        idx = torch.randint(len(data), (max(1, tokens // length),), device="cuda", generator=generator)
        seq = data[idx].long()
        x, y = seq[:, :-1], seq[:, 1:]
        return torch.where(x >= 0, x, -1 - x), torch.where(y >= 0, y, -100)


def objective(model, x, y, reduction="mean"):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction=reduction)


def update(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = objective(model, x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()
    return loss.detach()


class GraphStep:
    """Fixed-shape pretraining step. Data sampling stays outside the captured graph."""
    def __init__(self, model, opt, x, y):
        self.x, self.y = x.contiguous().clone(), y.contiguous().clone()
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.loss = update(model, opt, self.x, self.y)

    def __call__(self, x, y):
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.loss


@torch.no_grad()
def validate(model, corpus, stage, tokens):
    gpu_rng = torch.Generator(device="cuda").manual_seed(9102)
    rng = random.Random(9102)
    total = torch.zeros((), device="cuda")
    count = torch.zeros((), device="cuda", dtype=torch.int64)
    for _ in range(12):
        x, y = corpus.batch(stage, "val", tokens, rng, gpu_rng)
        total += objective(model, x, y, "sum")
        count += (y != -100).sum()
    return (total / count).item()


def optimizer(model, lr):
    decay = [p for p in model.parameters() if p.ndim > 1]
    norms = [p for p in model.parameters() if p.ndim == 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                              {"params": norms, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=True, capturable=True)


def publish_weight(snapshot, dest):
    temp = dest.with_suffix(".partial")
    shutil.copyfile(snapshot, temp)
    temp.replace(dest)


def run(data, out, deadline, smoke=False, commit=lambda: None):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise FileExistsError(f"Run already contains metrics: {out}")
    history = out / "weights"
    history.mkdir(exist_ok=True)
    shutil.copyfile(data / "tokenizer.json", out / "tokenizer.json")
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["sample"] != smoke:
        raise ValueError("Sample corpus and smoke mode must be used together")
    torch.manual_seed(3407)
    rng = random.Random(3407)
    device = torch.cuda.get_device_name()
    corpus = Corpus(data)
    corpus_gib = torch.cuda.memory_allocated() / 2**30
    model = GPT().cuda()
    lr = torch.tensor(0.0002, device="cuda")
    opt = optimizer(model, lr)
    params = sum(p.numel() for p in model.parameters())
    elapsed = lambda: round(time.time() - start, 2)
    stats = {"pt": {"steps": 0, "positions": 0, "targets": 0},
             "sft": {"steps": 0, "positions": 0, "targets": 0}}
    log_path = out / "metrics.jsonl"

    def log(event, **values):
        row = {"event": event, "seconds": elapsed(), **values}
        line = json.dumps(row, allow_nan=False)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if event == "progress":
            print(f"[{row['seconds']:7.1f}s] {values['stage'].upper():3s}  "
                  f"step {values['step']:>7,}  mean loss {values['mean_loss']:.3f}  "
                  f"lr {values['lr']:.2e}  {values['positions_per_sec']:,} pos/s  "
                  f"{values['targets']:,} target tokens  {values['remaining_s']:.0f}s left", flush=True)
        else:
            print(line, flush=True)

    log("setup", device=device, torch=str(torch.__version__), cuda=torch.version.cuda,
        params=params, corpus_gib=corpus_gib, seed=3407, smoke=smoke)

    def step(stage, budget, graph=None):
        x, y = corpus.batch(stage, "train", budget, rng)
        loss = graph(x, y) if graph else update(model, opt, x, y)
        stats[stage]["steps"] += 1
        stats[stage]["positions"] += y.numel()
        if stage == "pt":
            n = y.numel()
            stats[stage]["targets"] += n
        else:
            n = (y >= 0).sum()
            sft_targets.add_(n)
        window_loss.add_(loss.double() * n)
        return loss

    sft_targets = torch.zeros((), dtype=torch.int64, device="cuda")
    window_loss = torch.zeros((), dtype=torch.float64, device="cuda")
    bench_deadline = min(start + 540, start + (deadline - start) * .14)
    def measure(budget, graph=None):
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            step("pt", budget, graph)
        torch.cuda.synchronize()
        t = time.perf_counter()
        repeats = 2 if smoke else 12
        for _ in range(repeats):
            loss = step("pt", budget, graph)
        torch.cuda.synchronize()
        speed = repeats * budget / (time.perf_counter() - t)
        log("bench", batch=budget // 384, mode="graph" if graph else "eager",
            positions_per_sec=round(speed), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            loss=round(loss.item(), 4))
        return speed

    val_budget = 384 * (2 if smoke else 12)
    log("validation", stage="pt", when="initial", loss=validate(model, corpus, "pt", val_budget))
    candidates = (2, 4) if smoke else (16, 32, 64, 96, 128)
    best_speed, budget = 0, candidates[0] * 384
    for batch in candidates:
        if best_speed and time.time() >= bench_deadline:
            break
        try:
            speed = measure(batch * 384)
            if speed > best_speed * 1.015:
                best_speed, budget = speed, batch * 384
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            log("out_of_memory", batch=batch)
            break
    gc.collect()
    torch.cuda.empty_cache()
    graph = None
    if not smoke and time.time() < bench_deadline:
        try:
            x, y = corpus.batch("pt", "train", budget, rng)
            candidate = GraphStep(model, opt, x, y)
            if measure(budget, candidate) > best_speed:
                graph = candidate
            del candidate
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            log("graph_unavailable", message=str(exc)[:320])
    log("selected", positions_per_step=budget, graph=bool(graph))
    stage_start = time.time()
    pt_end = stage_start + (deadline - stage_start) * .65
    checkpoint_every = 180
    best_sft = float("inf")
    for stage, end, peak in (("pt", pt_end, 0.0014), ("sft", deadline, 0.00038)):
        stage_start = time.time()
        if stage == "sft":
            graph = None
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            opt = optimizer(model, lr)
            log("validation", stage=stage, when="before_sft", loss=validate(model, corpus, stage, val_budget))
        warm_steps = 14 if smoke else (80 if stage == "pt" else 35)
        next_ckpt = stage_start + (75 if not smoke else checkpoint_every)
        last_log, last_pos = stage_start, stats[stage]["positions"]
        last_targets = stats[stage]["targets"]
        window_loss.zero_()
        i = 0
        while True:
            now = time.time()
            fraction = min(1.0, max(0.0, (now-stage_start) / max(1, end-stage_start)))
            warmup = min(1., (i + 1) / warm_steps)
            rate = peak * (.10 + .90 * (1 + math.cos(math.pi * fraction)) / 2) * (.15 + .85 * warmup)
            lr.fill_(rate)
            loss = step(stage, budget, graph)
            i += 1
            # Bound queued asynchronous work relative to the wall-clock cutoff.
            if i % 8 == 0 or smoke:
                torch.cuda.synchronize()
            if now - last_log >= (12 if smoke else 30) or i == 1:
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"{stage} non-finite loss")
                stamp = time.time()
                pos = stats[stage]["positions"]
                targets = sft_targets.item() if stage == "sft" else pos
                mean = window_loss.item() / max(1, targets - last_targets)
                window_loss.zero_()
                last_targets = targets
                log("progress", stage=stage, step=stats[stage]["steps"], positions=pos, lr=rate,
                    targets=targets, remaining_s=max(0., deadline-stamp),
                    loss=loss_value, mean_loss=mean, positions_per_sec=round((pos-last_pos)/max(.001, stamp-last_log)))
                last_log, last_pos = stamp, pos
            if now >= next_ckpt or time.time() >= end:
                if stage == "sft":
                    stats["sft"]["targets"] = sft_targets.item()
                val = validate(model, corpus, stage, val_budget)
                log("validation", stage=stage, when="checkpoint", loss=val, **stats[stage])
                meta = {"stage": stage, "val_loss": val, "seed": 3407, "stats": stats}
                snapshot = history / f"{stage}-step{stats[stage]['steps']:08d}.pt"
                if snapshot.exists():
                    raise FileExistsError(snapshot)
                model.save(snapshot, meta)
                publish_weight(snapshot, out / (stage + ".pt"))
                if stage == "sft" and val < best_sft:
                    best_sft = val
                    publish_weight(snapshot, out / "best.pt")
                log("snapshot", stage=stage, step=stats[stage]["steps"], file=snapshot.relative_to(out).as_posix(),
                    bytes=snapshot.stat().st_size, loss=val)
                commit()
                print(f"Saved {snapshot.name}  ({snapshot.stat().st_size / 1e6:.2f} MB)", flush=True)
                next_ckpt = time.time() + checkpoint_every
                if time.time() >= end:
                    break
    log("complete", stats=stats, best_sft_loss=best_sft)
    commit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    run(args.data, args.out, time.time() + args.seconds, smoke=True)
