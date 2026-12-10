"""Launch the main B300 run from a local terminal, then collect and publish its outputs."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

from fetch import fetch

ROOT = Path(__file__).resolve().parent
RUN_ID = "zh25-main-01"
SECONDS = 3900


def command(*args, stdout=None):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, "-X", "utf8", *map(str,args)], cwd=ROOT, env=env,
                   stdout=stdout, check=True)


def run_exists(volume):
    roots = {e.path.strip("/") for e in volume.listdir("/")}
    return "runs" in roots and any(e.path.strip("/") == "runs/" + RUN_ID for e in volume.listdir("/runs"))


def drive_copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def collect(export_dir=None):
    run = ROOT / "runs" / RUN_ID
    fetch(RUN_ID, run)
    logs = run / "metrics.jsonl"
    if not logs.exists():
        print("远端已创建运行目录，尚无已提交的训练日志。")
        return
    complete = json.loads(logs.read_text(encoding="utf-8").splitlines()[-1])["event"] == "complete"
    figures = run / "figures"
    command("figures.py", "--runs", run, "--logs-only", "--out", figures)
    weights = run / "weights"
    if weights.exists():
        shutil.copy2(run/"tokenizer.json", weights/"tokenizer.json")
    if complete and (run/"best.pt").exists():
        checkpoints = [run/"pt.pt"]
        sft = sorted(weights.glob("sft-step*.pt"))
        if len(sft)>2:
            checkpoints.append(sft[len(sft)//2])
        checkpoints.append(run/"best.pt")
        for ckpt in checkpoints:
            dest = run/("samples-"+ckpt.stem+".json")
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb") as f:
                command("chat.py","--model",ckpt,"--eval",stdout=f)
            json.loads(tmp.read_text(encoding="utf-8"))
            tmp.replace(dest)
    if export_dir is not None:
        for src in sorted(run.rglob("*")):
            if not src.is_file() or src.suffix == ".partial":
                continue
            rel = src.relative_to(run)
            if src.is_relative_to(figures):
                dest = export_dir/"实验图表"/RUN_ID/src.name
            elif src.suffix == ".pt" or src.name == "tokenizer.json":
                dest = export_dir/"模型权重"/RUN_ID/rel
            else:
                dest = export_dir/"实验记录"/RUN_ID/rel
            drive_copy(src,dest)
        print("已写入额外导出目录。", export_dir)
    print("本地实验目录", run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true",help="Read local and remote inputs, then exit")
    parser.add_argument("--collect-only",action="store_true",help="Only fetch committed output")
    parser.add_argument("--export-dir",type=Path,help="Optional directory for a second copy of the results")
    args = parser.parse_args()
    volume = modal.Volume.from_name("xiaohua-zh25-v1")
    existing = run_exists(volume)
    if not existing:
        names = {Path(e.path).name for e in volume.listdir("/corpus")}
        required = {"manifest.json","curation.json","tokenizer.json","pt-train.bin","pt-val.bin"}
        for split in ("train","val"):
            for b in (128,256,384):
                required.update([f"sft-{split}-{b}.bin",f"sft-{split}-{b}-exclude.npy"])
        if missing := required - names:
            raise RuntimeError(f"Missing files in Modal /corpus: {sorted(missing)}")
    print(f"实验 {RUN_ID} · B300 · 函数时长上限 {SECONDS//60} 分钟 · 每阶段首个快照约 75 秒，之后约每 3 分钟保存",flush=True)
    if args.check_only:
        print(f"准备检查完成。现有运行目录 {existing}。")
    elif existing:
        print("检测到同名实验，取回已有结果。",flush=True)
        collect(args.export_dir)
    elif args.collect_only:
        parser.exit(message="所选实验还没有云端输出。\n")
    else:
        try:
            command("-m","modal","run","-d","modal_train.py","--run-id",RUN_ID,"--seconds",SECONDS)
        except subprocess.CalledProcessError:
            if run_exists(volume):
                collect(args.export_dir)
            raise
        collect(args.export_dir)
