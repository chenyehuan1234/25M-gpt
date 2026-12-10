"""Render the completed run as a set of report-ready Chinese charts."""
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from figures import ROOT, records, sft_statistics, style
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

RUN = ROOT / "runs" / "zh25-main-01"
CORPUS = ROOT / "data" / "full"
OUT = RUN / "figures" / "report"
PAPER, INK, MUTED, GRID = "#FAF8F3", "#182936", "#526574", "#E0E4E1"
BLUE, TEAL, GOLD = "#2C5FC0", "#007E6D", "#AC5124"
LIGHT_BLUE, LIGHT_TEAL = "#DBE7F9", "#D9EEE5"
STAGES = (("pt", "预训练", BLUE), ("sft", "对话微调", TEAL))
LOG = "来源  正式训练 metrics.jsonl"


def canvas(number, title, subtitle, note):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=PAPER)
    fig.text(.065, .91, "小话 GPT  /  B300 正式训练", size=11, weight="bold", color=TEAL)
    fig.text(.935, .91, f"{RUN.name}  /  {number:02d}", ha="right", color=MUTED)
    fig.text(.063, .826, title, size=25, weight="bold")
    fig.text(.065, .762, subtitle, size=11.3, color=MUTED)
    fig.add_artist(Line2D([.065, .935], [.105, .105], color=GRID, lw=1, transform=fig.transFigure))
    fig.text(.065, .062, note, size=9.3, color=MUTED)
    return fig


def panels(fig, widths=(1, 1), gap=.29):
    grid = fig.add_gridspec(1, 2, left=.108, right=.936, bottom=.219, top=.656,
                           width_ratios=widths, wspace=gap)
    return fig.add_subplot(grid[0]), fig.add_subplot(grid[1])


def labels(ax, title, x, y):
    ax.set_title(title, loc="left", pad=14, weight="bold")
    ax.set_xlabel(x, labelpad=9)
    ax.set_ylabel(y, labelpad=9)
    ax.grid(axis="y", color=GRID)


def clock(seconds):
    m, s = divmod(round(seconds), 60)
    return f"{m:02d}:{s:02d}"


def event_xy(rows, x, y, x_div=1, y_div=1):
    return [r.get(x, 0) / x_div for r in rows], [r[y] / y_div for r in rows]


def overview(progress, check, selected, complete):
    stats = complete["stats"]
    total = sum(s["positions"] for s in stats.values()) / 1e9
    steps = sum(s["steps"] for s in stats.values())
    cut = check["sft"][0]["seconds"]
    fig = canvas(1, "一张图看完小话的正式训练",
                 "单张 NVIDIA B300 训练 25.3M 参数，先学习文本续写，再学习对话回复。",
                 LOG + "  ·  圆点标记检查点。预训练与 SFT 各自使用对应的留出数据。")
    stats_top = (
        (clock(complete["seconds"]), "程序耗时（分:秒）", INK),
        (f"{total:.2f}B", "累计处理位置", BLUE),
        (f"{steps:,}", "日志记录训练步数", INK),
        (f"{complete['best_sft_loss']:.3f}", "最低 SFT 验证交叉熵", TEAL),
    )
    for x, (value, label, color) in zip([.065, .289, .514, .739], stats_top):
        fig.text(x, .633, value, size=30, weight="bold", color=color)
        fig.text(x, .582, label, size=11, color=MUTED)
    ax = fig.add_axes([.108, .228, .805, .29])
    offset = 0
    for stage, label, color in STAGES:
        start = selected["seconds"] if stage == "pt" else cut
        tx, ty = event_xy([*progress[stage], check[stage][-1]], "seconds", "positions", 60, 1e9)
        tx, ty = [start/60, *tx], np.array([0, *ty]) + offset
        ax.plot(tx, ty, lw=2.7, color=color)
        ax.fill_between(tx, offset, ty, color=color, alpha=.12)
        vx, vy = event_xy(check[stage][1:], "seconds", "positions", 60, 1e9)
        ax.scatter(vx, np.array(vy)+offset, s=23, facecolor=PAPER, edgecolor=color, zorder=4)
        ax.text((tx[0]+tx[-1])/2, 5.55, f"{label}  ·  {stats[stage]['positions']/1e9:.2f}B",
                ha="center", color=color, weight="bold")
        offset += stats[stage]["positions"]/1e9
    ax.axvline(cut/60, lw=1, ls="--", color=MUTED, alpha=.65)
    ax.annotate("切换至 SFT\n"+clock(cut), (cut/60, 2.1), xytext=(8,-12),
                textcoords="offset points", color=MUTED, size=9)
    ax.set(xlim=(0, 66), ylim=(0, 5.95), xticks=range(0, 61, 10))
    labels(ax, "", "程序启动后经过时间（分钟）", "累计位置（十亿）")
    return fig


def convergence(stage, progress, validation):
    is_sft = stage == "sft"
    first, end = validation[0]["loss"], validation[-1]["loss"]
    if is_sft:
        title = "对话微调降低了留出回复的预测损失"
        sub = f"同一 SFT 留出集   {first:.3f} → {end:.3f} nat，降幅 {1-end/first:.1%}。"
        note = "SFT 损失仅统计助手监督 token。验证起点为完成预训练后的权重。"
        key, divisor, x_title, color = "targets", 1e6, "累计助手监督 token（百万）", TEAL
    else:
        title = "预训练损失在早期快速下降"
        sub = f"预训练留出集   {first:.3f} → {validation[1]['loss']:.3f} → {end:.3f} nat（初始、首个及最终检查点）。"
        note = "训练曲线为日志中的区间均值，验证点来自固定留出数据。"
        key, divisor, x_title, color = "positions", 1e9, "累计处理位置（十亿）", BLUE
    fig = canvas(3 if is_sft else 2, title, sub, LOG+"  ·  "+note)
    whole, detail = panels(fig, widths=(.94, 1.06))
    vx, vy = event_xy(validation, key, "loss", divisor)
    px, py = event_xy(progress, key, "mean_loss", divisor)
    detail_start = int(np.searchsorted(px, vx[1]))
    for ax, first_p, first_v in [(whole, 0, 0), (detail, detail_start, 1)]:
        ax.plot(px[first_p:], py[first_p:], lw=1.8, color=color, alpha=.8, label="训练区间均值")
        ax.plot(vx[first_v:], vy[first_v:], lw=2.15, color=GOLD, marker="o", ms=4.6,
                mfc=PAPER, label="留出验证")
    labels(whole, "从训练起点看全程", x_title, "交叉熵（nat）")
    labels(detail, "首次检查点之后", x_title, "交叉熵（nat）")
    whole.margins(x=.08, y=.15)
    whole.legend(loc="upper right", fontsize=9)
    whole.annotate(f"{vy[0]:.3f}", (vx[0],vy[0]), xytext=(8,11), textcoords="offset points",
                   color=GOLD, weight="bold")
    detail.set_xlim(max(0, vx[1]-.035*vx[-1]), vx[-1]*1.06)
    visible = py[detail_start:] + vy[1:]
    pad = (max(visible)-min(visible))*.16
    detail.set_ylim(min(visible)-pad, max(visible)+pad)
    detail.yaxis.set_major_locator(MaxNLocator(6))
    for i,alignment,offset in [(1,"left",8),(-1,"right",-5)]:
        detail.annotate(f"{vy[i]:.3f}", (vx[i],vy[i]), xytext=(offset,10), ha=alignment,
                        textcoords="offset points", color=GOLD, weight="bold")
    return fig


def runtime(progress, check):
    middle = [median(r["positions_per_sec"] for r in progress[s])/1e6 for s,_,_ in STAGES]
    fig = canvas(4, "实测吞吐与学习率轨迹",
                 f"区间吞吐中位数   预训练 {middle[0]:.3f}M  /  对话微调 {middle[1]:.3f}M 位置每秒。",
                 LOG+"  ·  SFT 启动区间仅 1 步。SFT 的处理量包含提示和补齐位置。")
    speed, lr = panels(fig)
    cut = check["sft"][0]["seconds"]/60
    for ax in (speed,lr):
        ax.axvspan(0,cut,color=LIGHT_BLUE,alpha=.55,zorder=0)
        ax.axvspan(cut,65,color=LIGHT_TEAL,alpha=.55,zorder=0)
        ax.set(xlim=(0,65),xticks=[0,15,30,45,60])
    for stage,label,color in STAGES:
        x,y = event_xy(progress[stage],"seconds","positions_per_sec",60,1e6)
        speed.plot(x,y,color=color,lw=1.7,marker="o",ms=2.5,label=label)
        x,y = event_xy(progress[stage],"seconds","lr",60,1e-4)
        lr.plot(x,y,color=color,lw=2.1)
    speed.set_ylim(0,1.65)
    lr.set_ylim(0,None)
    speed.legend(loc="lower left",fontsize=9)
    r = progress["sft"][0]
    speed.annotate("SFT 启动采样", (r["seconds"]/60,r["positions_per_sec"]/1e6),
                   xytext=(10,27),textcoords="offset points",color=TEAL,size=9,
                   arrowprops={"arrowstyle":"-","color":TEAL})
    labels(speed,"每个日志区间的吞吐","经过时间（分钟）","处理速度（百万位置 / 秒）")
    labels(lr,"实际使用的学习率","经过时间（分钟）","学习率（× 10⁻⁴）")
    return fig


def batch(bench, selected):
    eager = [r for r in bench if r["mode"]=="eager"]
    graph = next(r for r in bench if r["mode"]=="graph")
    winner = next(r for r in eager if r["batch"]==graph["batch"])
    gain = graph["positions_per_sec"]/winner["positions_per_sec"]-1
    fig = canvas(5, "启动测速选中了每步 128 序列",
                 f"实跑每步 {selected['positions_per_step']:,} 个位置。同为 128 序列，CUDA Graph 短测快 {gain:.1%}。",
                 LOG+"  ·  每条 384 个位置。右图采用普通执行的 PyTorch 峰值已分配显存。")
    ax,mem = panels(fig)
    _,values = event_xy(eager,"batch","positions_per_sec",1,1e6)
    slots = np.arange(len(eager))
    batches = [str(r["batch"]) for r in eager]
    index = eager.index(winner)
    g = graph["positions_per_sec"]/1e6
    ax.plot(slots,values,color=BLUE,lw=2.4,marker="o",mfc=PAPER)
    ax.fill_between(slots,.72,values,color=LIGHT_BLUE,alpha=.65)
    ax.scatter(index,g,marker="D",color=TEAL,s=55,zorder=5)
    ax.annotate(f"CUDA Graph  {g:.3f}",(index,g),xytext=(-4,17),textcoords="offset points",
                ha="right",color=TEAL,weight="bold")
    ax.set(ylim=(.72,1.64),xlim=(-.25,slots[-1]+.33))
    bars = mem.bar(slots,[r["peak_gib"] for r in eager],color=LIGHT_BLUE,width=.59,
                   edgecolor=BLUE,linewidth=.75)
    mem.bar_label(bars,fmt="%.2f",padding=5,color=BLUE,weight="bold")
    mem.set_ylim(0,16)
    for a in (ax,mem):
        a.set_xticks(slots,batches)
    labels(ax,"普通执行与选中配置","序列数 / 步","吞吐（百万位置 / 秒）")
    labels(mem,"普通执行的显存占用","序列数 / 步","峰值已分配显存（GiB）")
    return fig


def corpus_mix(splits, table, excluded):
    train = [r for r in table if r["split"]=="train"]
    rows = sum(r["rows"] for r in train)
    fig = canvas(6, "SFT 语料如何使用 384-token 窗口",
                 f"按长度分入 128、256、384 三个桶。过滤 {excluded:,} 条后，保留 {rows:,} 条训练样本。",
                 "来源  正式分词语料及过滤索引  ·  助手回复和结束符用于监督。")
    lens,mix = panels(fig)
    edges = np.arange(0,385,16)
    positions = np.arange(len(splits["train"]))
    # Group the full-window sequences into the last 16-position bin.
    positions = np.minimum(positions,383)
    for split,label,color in [("train","训练集",BLUE),("val","留出验证集",GOLD)]:
        counts,_ = np.histogram(positions,bins=edges,weights=splits[split])
        if split=="train":
            lens.stairs(counts/counts.sum()*100,edges,fill=True,color=LIGHT_BLUE)
        lens.stairs(counts/counts.sum()*100,edges,label=label,color=color,lw=1.8)
    lens.legend(loc="upper left",fontsize=9)
    lens.set(xlim=(0,384),xticks=[0,64,128,192,256,320,384])
    labels(lens,"有效序列长度分布","每条样本使用的位置","样本占比 / 16 个位置")
    slots = np.arange(len(train))
    bottom = np.zeros(len(train))
    for key,label,color in [("assistant","助手监督",TEAL),("prompt","提示与标记",BLUE),
                            ("pad","补齐","#DCE1E0")]:
        fraction = 100*np.array([r[key]/(r["rows"]*r["bucket"]) for r in train])
        bars = mix.bar(slots,fraction,bottom=bottom,width=.61,color=color,label=label)
        if key=="assistant":
            mix.bar_label(bars,labels=[f"{x:.1f}%" for x in fraction],label_type="center",
                          color="white",weight="bold")
        bottom += fraction
    mix.set_xticks(slots,[f"{r['bucket']}\n{r['rows']/1e4:.1f} 万条" for r in train])
    mix.set(ylim=(0,119),yticks=[0,25,50,75,100])
    mix.legend(ncols=3,loc="upper center",fontsize=8.7,columnspacing=1)
    labels(mix,"各长度桶的位置构成","训练样本长度桶","计算位置占比")
    for a in (lens,mix):
        a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    return fig


def response_lengths(heat):
    counts = heat.sum(axis=1)
    q50,q90,q99 = np.searchsorted(np.cumsum(counts),np.array([.50,.90,.99])*counts.sum())
    fig = canvas(7, "模型在微调时见过多长的回复",
                 f"每条训练样本的助手监督长度中位数为 {q50} token，P90 为 {q90}，P99 为 {q99}。",
                 "来源  正式 SFT 训练集  ·  多轮样本累计所有助手回复及结束符。热图每格 8 × 8。")
    ax,survival = panels(fig,gap=.38)
    hist = np.pad(heat,((0,7),(0,6))).reshape(49,8,49,8).sum(axis=(1,3))
    mesh = ax.pcolormesh(np.arange(50)*8,np.arange(50)*8,np.ma.masked_equal(hist,0),
                         norm=LogNorm(vmin=1,vmax=hist.max()),cmap="viridis",shading="flat")
    fig.colorbar(mesh,ax=ax,pad=.045,fraction=.053,label="样本数（对数）")
    labels(ax,"序列长度与助手长度","整条样本使用的位置","助手监督 token 数")
    ax.grid(False)
    ax.set(xlim=(0,384),ylim=(0,384),xticks=[0,128,256,384],yticks=[0,128,256,384])
    tail = np.cumsum(counts[::-1])[::-1]*100/counts.sum()
    x = np.arange(len(tail))
    survival.fill_between(x,tail,color=LIGHT_TEAL)
    survival.plot(x,tail,color=TEAL,lw=2.4)
    labels(survival,"达到指定回复长度的比例","样本至少包含的助手 token 数","训练样本占比")
    survival.set(xlim=(0,384),ylim=(0,105),xticks=[0,64,128,192,256,320,384])
    survival.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for n in (128,256,320):
        survival.scatter(n,tail[n],color=GOLD,s=33,zorder=4)
        survival.annotate(f"{tail[n]:.1f}%",(n,tail[n]),xytext=(0,10),ha="center",
                          textcoords="offset points",color=GOLD,weight="bold")
    return fig


def exposure(stats, manifest, table):
    base = np.array([manifest["stats"]["pretrain_hq.jsonl"]["train_tokens"],
                     sum(r["assistant"] for r in table if r["split"]=="train")])/1e9
    supervised = np.array([stats[s]["targets"]/1e9 for s,_,_ in STAGES])
    positions = np.array([stats[s]["positions"]/1e9 for s,_,_ in STAGES])
    fig = canvas(8, "一次训练读了多少 token",
                 f"累计处理 {positions.sum():.2f}B 个位置。对话微调中有 {supervised[1]/positions[1]:.1%} 的计算位置直接计入损失。",
                 "来源  metrics.jsonl、manifest.json 及正式分词数据  ·  采样允许重复，倍数表示等效曝光。")
    pos,rep = panels(fig)
    stages = [s[1] for s in STAGES]
    bars = pos.bar(stages,supervised,color=[BLUE,TEAL],width=.54)
    pos.bar(stages,positions-supervised,bottom=supervised,color="#DCE1E0",width=.54)
    pos.bar_label(bars,labels=[f"{x:.2f}B 监督" for x in supervised],label_type="center",
                  color="white",weight="bold")
    pos.text(1,(positions[1]+supervised[1])/2,f"{positions[1]-supervised[1]:.2f}B 其余",
             ha="center",va="center",color=INK)
    pos.set_ylim(0,4)
    labels(pos,"处理位置与监督位置","训练阶段","位置数（十亿）")
    for i,color in enumerate((BLUE,TEAL)):
        start,end = base[i],supervised[i]
        rep.hlines(i,start,end,color=color,lw=3,alpha=.6)
        rep.scatter([start,end],[i,i],facecolors=[PAPER,color],edgecolors=color,s=62,zorder=3)
        rep.text(start,i-.16,f"{start:.3f}B",color=MUTED,ha="center")
        rep.text(end,i-.16,f"{end:.2f}B",color=color,ha="center")
        rep.text((start+end)/2,i+.18,f"{end/start:.2f}×",color=color,ha="center",weight="bold",size=12)
    rep.set_yticks([0,1],stages)
    rep.set(xlim=(0,3.85),ylim=(1.53,-.46))
    rep.text(.04,.014,"空心点  语料基数     实心点  累计监督",transform=rep.transAxes,color=MUTED,size=9)
    labels(rep,"监督 token 的等效曝光倍数","监督 token 数（十亿）","")
    return fig


def main():
    style()
    plt.rcParams.update({"axes.facecolor":PAPER,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":MUTED,"ytick.color":MUTED,"axes.titlesize":13})
    log = records(RUN/"metrics.jsonl")
    manifest = json.loads((RUN/"manifest.json").read_text(encoding="utf-8"))
    curation = json.loads((RUN/"curation.json").read_text(encoding="utf-8"))
    for filename, expected in (("manifest.json",manifest),("curation.json",curation)):
        if json.loads((CORPUS/filename).read_text(encoding="utf-8")) != expected:
            raise ValueError(f"Corpus {filename} does not match this run")
    splits,heat,table = sft_statistics(CORPUS)
    assert all(r["rows"]==curation[f"sft-{r['split']}-{r['bucket']}"]["kept"] for r in table)
    excluded = sum(r["excluded"] for k,r in curation.items() if k.startswith("sft-train-"))
    p = {s:[r for r in log if r["event"]=="progress" and r["stage"]==s] for s,_,_ in STAGES}
    v = {s:[r for r in log if r["event"]=="validation" and r["stage"]==s] for s,_,_ in STAGES}
    done = next(r for r in log if r["event"]=="complete")
    selected = next(r for r in log if r["event"]=="selected")
    bench = [r for r in log if r["event"]=="bench"]
    charts = [
        ("01-训练总览",overview(p,v,selected,done)),
        ("02-预训练收敛",convergence("pt",p["pt"],v["pt"])),
        ("03-SFT收敛",convergence("sft",p["sft"],v["sft"])),
        ("04-吞吐与学习率",runtime(p,v)),
        ("05-B300批量测试",batch(bench,selected)),
        ("06-SFT语料的长度与构成",corpus_mix(splits,table,excluded)),
        ("07-助手监督长度分布",response_lengths(heat)),
        ("08-Token用量与等效曝光",exposure(done["stats"],manifest,table)),
    ]
    OUT.mkdir(parents=True,exist_ok=True)
    package = OUT.parent/"小话GPT-正式训练图表.zip"
    with ZipFile(package,"w",ZIP_DEFLATED) as z:
        for name,fig in charts:
            for ext in ("png","svg"):
                target = OUT/f"{name}.{ext}"
                fig.savefig(target,dpi=220,metadata={"Creator":"Xiaohua GPT","Title":name})
                z.write(target,target.name)
            plt.close(fig)
    print(package)


if __name__ == "__main__":
    main()
