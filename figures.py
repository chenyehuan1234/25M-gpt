"""Regenerate PNG and vector SVG figures from experiment logs, tokens and BF16 weights."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parent
BLUE, GREEN, GOLD, GRAY = "#275BB5", "#007C71", "#BD5527", "#637184"
PAPER, INK, GRID = "#FBFAF7", "#172D42", "#DCE1E3"


def style():
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN"):
        if any(f.name == font for f in font_manager.fontManager.ttflist):
            break
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "axes.unicode_minus": False,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "axes.edgecolor": GRID,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.7, "legend.frameon": False, "font.size": 10,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 5,
        "svg.fonttype": "path", "svg.hashsalt": "xiaohua-zh25",
    })


def sheet(tag, title, subtitle, count=2):
    fig, axes = plt.subplots(1, count, figsize=(12, 5.9), squeeze=False)
    fig.subplots_adjust(left=.085, right=.955, bottom=.24, top=.70, wspace=.33)
    fig.text(.075, .91, tag, color=GREEN, size=10, weight="bold")
    fig.text(.073, .80, title, size=22, weight="bold")
    fig.text(.075, .735, subtitle, size=10, color=GRAY)
    return fig, axes[0]


def save(fig, out, name, note):
    fig.text(.075, .065, note, size=9, color=GRAY)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / (name + "." + ext), dpi=180, metadata={"Creator": "Xiaohua GPT"})
    plt.close(fig)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def run_figures(run, out):
    rows = records(run / "metrics.jsonl")
    setup = next(r for r in rows if r["event"] == "setup")
    device = setup["device"].replace("NVIDIA GeForce RTX", "RTX").replace(" Laptop GPU", " Laptop")
    tag = f"小话 GPT   /   {device}   /   {run.name}"
    write_csv(out / (run.name + "-metrics.csv"), rows)
    bench = [r for r in rows if r["event"] == "bench"]
    if bench:
        fig, (ax, mem) = sheet(tag, "每步放多少条序列，训练最快？",
                               "每条序列 384 个 token，计时覆盖采样、前向传播、反向传播和参数更新。")
        eager = [r for r in bench if r["mode"] == "eager"]
        bs = [r["batch"] for r in eager]
        ax.plot(bs, [r["positions_per_sec"]/1e4 for r in eager], "o-", color=BLUE, lw=2.3, label="普通执行")
        graph = [r for r in bench if r["mode"] == "graph"]
        if graph:
            ax.scatter([r["batch"] for r in graph], [r["positions_per_sec"]/1e4 for r in graph],
                       marker="D", color=GOLD, s=63, edgecolors=PAPER, label="CUDA Graph", zorder=5)
        ax.set(xlabel="每步序列数", ylabel="吞吐（万 token / 秒）", xticks=bs, ylim=(0, None))
        ax.legend(loc="lower right")
        bars = mem.bar([str(n) for n in bs], [r["peak_gib"] for r in eager], color=GREEN, width=.58)
        mem.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        mem.margins(y=.2)
        mem.set(xlabel="普通执行 · 每步序列数", ylabel="峰值已分配显存（GiB）")
        save(fig, out, run.name+"-batch", "数据来自真实语料短测。右图采用 PyTorch 的普通执行显存计数，CUDA Graph 的私有内存池口径另计。")

    progress = [r for r in rows if r["event"] == "progress"]
    vals = [r for r in rows if r["event"] == "validation"]
    stages = [s for s in ("pt", "sft") if any(r["stage"] == s for r in progress+vals)]
    if not stages:
        return
    fig, axes = sheet(tag, "训练损失和留出验证损失", "横轴为各阶段累计处理的序列位置。验证点使用固定随机种子抽取的留出数据。", len(stages))
    fig.subplots_adjust(top=.63)
    for ax, stage in zip(axes, stages):
        tr = [r for r in progress if r["stage"] == stage]
        va = [r for r in vals if r["stage"] == stage]
        ax.plot([r["positions"]/1e6 for r in tr], [r.get("mean_loss", r["loss"]) for r in tr], "o-", lw=2.1, ms=5,
                color=BLUE, label="区间训练均值" if tr and "mean_loss" in tr[0] else "训练批次")
        ax.scatter([r.get("positions",0)/1e6 for r in va], [r["loss"] for r in va], color=GOLD, marker="D", s=58, label="留出验证", zorder=4)
        for r in va:
            ax.annotate(f"{r['loss']:.2f}", (r.get("positions",0)/1e6, r["loss"]),
                        xytext=(2,8), textcoords="offset points", color=GOLD, size=9)
        ax.set(title="预训练" if stage == "pt" else "对话微调", ylabel="交叉熵（nat / 监督 token）", xlabel="累计处理位置（百万）")
        ax.margins(x=.08,y=.19)
        ax.legend(loc="upper right")
    save(fig, out, run.name+"-loss", "蓝线连接训练日志采样点。菱形仅标出实际验证时刻。预训练和对话微调使用不同的监督目标。")
    if not progress:
        return
    fig, (speed, rate) = sheet(tag, "吞吐与学习率的时间轨迹", "横轴从训练程序启动时计算，包含语料载入、测速、验证和保存等开销。")
    for stage, label, color in (("pt","预训练",BLUE),("sft","对话微调",GREEN)):
        pts = [p for p in progress if p["stage"] == stage]
        if pts:
            times = [p["seconds"] / 60 for p in pts]
            speed.plot(times,[p["positions_per_sec"]/1e4 for p in pts], "o-", lw=2, color=color, label=label)
            rate.plot(times,[p["lr"]*1e3 for p in pts], "o-", lw=2, color=color)
    speed.set(ylabel="区间吞吐（万位置 / 秒）", xlabel="经过时间（分钟）", ylim=(0,None))
    rate.set(ylabel="学习率（× 10⁻³）", xlabel="经过时间（分钟）", ylim=(0,None))
    speed.legend()
    save(fig, out, run.name+"-runtime", "微调吞吐包含用户提示和补齐位置。阶段第一条记录的统计窗口较短。")


def sft_statistics(data):
    splits = {}
    heat = np.zeros((385, 386), np.int64)
    table = []
    for split in ("train", "val"):
        lengths = np.zeros(386, np.int64)
        for b in (128,256,384):
            x = np.memmap(data/f"sft-{split}-{b}.bin", mode="r", dtype="<i2").reshape(-1,b+1)
            keep = np.ones(len(x), bool)
            keep[np.load(data/f"sft-{split}-{b}-exclude.npy")] = False
            targets = valid = 0
            for i in range(0, len(x), 4096):
                chunk = x[i:i+4096][keep[i:i+4096]]
                supervised = chunk[:,1:] >= 0
                nt = supervised.sum(1)
                if not np.all(nt > 0):
                    raise ValueError("SFT row with no answer")
                # The last supervised token is EOS, followed only by padding.
                used = b - supervised[:,::-1].argmax(1)
                lengths += np.bincount(used, minlength=len(lengths))
                if split == "train":
                    np.add.at(heat, (nt, used), 1)
                targets += int(nt.sum())
                valid += int(used.sum())
            rows = int(keep.sum())
            table.append(dict(split=split,bucket=b,rows=rows,assistant=targets,prompt=valid-targets,pad=rows*b-valid))
        splits[split] = lengths
    return splits, heat, table


def corpus_figures(data, out):
    splits, heat, table = sft_statistics(data)
    write_csv(out/"sft-buckets.csv", table)
    fig,(lens, mix) = sheet("小话 GPT   /   正式语料", "一条对话用了多少上下文？", "长度来自完整分词语料，已应用教师身份过滤索引。横轴长度包含角色标记和结束符。")
    edges = np.arange(0,401,16)
    for key,label,color in (("train","训练集",BLUE),("val","验证集",GOLD)):
        counts, _ = np.histogram(np.arange(386), bins=edges, weights=splits[key])
        lens.stairs(counts*100/splits[key].sum(),edges,label=label,color=color,linewidth=2)
    lens.set(xlabel="已使用的预测位置 / 条",ylabel="样本比例（%）",xlim=(0,384))
    lens.legend()
    groups = [r for r in table if r["split"]=="train"]
    bottom=np.zeros(len(groups))
    for k,label,color in (("assistant","助手监督",GREEN),("prompt","提示与标记",BLUE),("pad","补齐","#C8D0D5")):
        pct=np.array([100*r[k]/(r["rows"]*r["bucket"]) for r in groups])
        mix.bar([str(r["bucket"]) for r in groups],pct,bottom=bottom,color=color,width=.56,label=label)
        if k=="assistant":
            for i,v in enumerate(pct): mix.text(i,v/2,f"{v:.1f}%",ha="center",va="center",color="white",weight="bold")
        bottom+=pct
    mix.set(xlabel="训练集 · 序列长度桶",ylabel="计算位置占比（%）",ylim=(0,117))
    mix.legend(ncols=3,loc="upper center",fontsize=8,columnspacing=.8)
    save(fig,out,"corpus-lengths","每条序列的第一个 token 只提供上下文。只有助手的回复正文和结束符计入微调损失。")
    response_counts = heat.sum(axis=1)
    fig,(density,tail)=sheet("小话 GPT   /   对话监督","训练集中有多少长回复？",
                             "横轴和纵轴统计每条训练样本。多轮样本包含其中所有助手回复及其结束符。")
    binned = np.pad(heat, ((0,7),(0,6))).reshape(49,8,49,8).sum(axis=(1,3))
    hm=density.pcolormesh(np.arange(50)*8,np.arange(50)*8,np.ma.masked_equal(binned,0),
                          norm=LogNorm(vmin=1,vmax=binned.max()),cmap="viridis",shading="flat",rasterized=True)
    density.grid(False)
    density.set(xlabel="整条对话已使用位置",ylabel="助手监督 token 数",xlim=(0,384),ylim=(0,384))
    fig.colorbar(hm,ax=density,pad=.02,label="样本数（对数）")
    survival=np.cumsum(response_counts[::-1])[::-1]*100/response_counts.sum()
    tail.plot(np.arange(len(survival)),survival,color=GREEN,lw=2.4)
    for x in (128,256,320):
        y=survival[x]
        tail.scatter(x,y,color=GOLD,s=32,zorder=5)
        tail.annotate(f"{y:.1f}%",(x,y),xytext=(1,8),textcoords="offset points",size=9)
    tail.set(xlabel="每条样本至少包含的助手 token 数",ylabel="达到该长度的样本（%）",xlim=(0,384),ylim=(0,105))
    save(fig,out,"corpus-response-length","左图按 8 × 8 个位置分箱。右图是实测尾部分布，窗口以外的长对话已在预处理时过滤或拆轮。")
    write_csv(out/"sft-target-lengths.csv",[{"assistant_targets":i,"examples":int(v)} for i,v in enumerate(response_counts)])
    pt=np.memmap(data/"pt-train.bin",dtype="<i2",mode="r")
    freq=np.zeros(6400,np.int64)
    for i in range(0,len(pt),2**20):
        freq+=np.bincount(pt[i:i+2**20],minlength=6400)
    ordered=np.sort(freq[freq>0])[::-1]
    rank=np.arange(1,len(ordered)+1)
    cover=np.cumsum(ordered)/ordered.sum()
    fig,(fr,cv)=sheet("小话 GPT   /   预训练语料","常用 token 占了多少文本？",f"完整训练流共 {len(pt):,} 个 token。按出现次数从高到低排列，保留角色和文档边界标记。")
    fr.loglog(rank,ordered,lw=2.4,color=BLUE)
    fr.set(xlabel="词元频率排名（对数）",ylabel="出现次数（对数）")
    cv.semilogx(rank,cover*100,color=GREEN,lw=2.4)
    for q in (.5,.9,.99):
        x=int(np.searchsorted(cover,q))+1
        cv.scatter(x,100*q,color=GOLD,s=32,zorder=3)
        cv.annotate(f"前 {x:,} 个 · {q:.0%}",(x,100*q),xytext=(-10,3),textcoords="offset points",ha="right",fontsize=8)
    cv.set(xlabel="包含的高频词元数（对数）",ylabel="累计 token 覆盖率（%）",ylim=(0,107))
    save(fig,out,"corpus-vocabulary","频数按 token ID 聚合，同一个汉字可能出现在多个不同的词元中。")
    write_csv(out/"pt-vocabulary-counts.csv",[{"token_id":i,"count":int(v)} for i,v in enumerate(freq)])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",type=Path,nargs="+",default=[ROOT/"runs"/"b300-paused",ROOT/"runs"/"smoke"])
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"full")
    parser.add_argument("--logs-only",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"figures")
    args=parser.parse_args()
    style()
    args.out.mkdir(parents=True,exist_ok=True)
    for path in args.runs:
        run_figures(path,args.out)
    if not args.logs_only:
        corpus_figures(args.data,args.out)
