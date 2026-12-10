"""Draw the model overview and one decoder block from the released configuration."""

from zipfile import ZIP_DEFLATED, ZipFile

from figures import style
from model import Config
from training_report import (
    BLUE, GOLD, GRID, INK, LIGHT_BLUE, LIGHT_TEAL, MUTED, OUT, PAPER, TEAL, canvas,
)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt


WARM = "#F3E5D5"


def drawing(fig):
    ax = fig.add_axes([.065, .144, .87, .56])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    return ax


def text(ax, x, y, label, size=10, color=MUTED, weight="normal", align="center"):
    ax.text(x, y, label, fontsize=size, ha=align, va="center", color=color,
            fontweight=weight, linespacing=1.45, zorder=5)


def box(ax, left, bottom, width, height, title, body, color=BLUE, fill=LIGHT_BLUE):
    patch = FancyBboxPatch((left, bottom), width, height,
                          boxstyle="round,pad=0,rounding_size=1.45",
                          facecolor=fill, edgecolor=color, linewidth=1.05, zorder=3)
    ax.add_patch(patch)
    text(ax, left + width/2, bottom + height*.72, title, 11.6, INK, "bold")
    text(ax, left + width/2, bottom + height*.33, body, 9.7, MUTED)


def arrow(ax, start, end, color=MUTED, style="-"):
    ax.add_patch(FancyArrowPatch(start, end, color=color, lw=1.35, linestyle=style,
                                 arrowstyle="-|>", mutation_scale=9, shrinkA=0, shrinkB=0, zorder=2))


def transfer(ax, source, target, y, color):
    for x1, x2 in zip(source, target):
        arrow(ax, (x1, y), (x2, y), color)


def overall(c, amount):
    embedding, decoder, norm = amount
    total = sum(amount)
    fig = canvas(9, "小话 GPT 的整体架构",
                 f"仅解码器语言模型   ·   {total:,} 参数   ·   {total*2/1e6:.2f} MB BF16 张量   ·   训练窗口 {c.context} token",
                 "来源  model.py  ·  B 为批量，T 为序列长度。图中标注全序列形状，生成时可只投影末位置。")
    ax = drawing(fig)
    stages = [
        (0, 13.8, "输入分词", f"{c.vocab:,} 词 BPE\nB × T 个词元 ID", TEAL, LIGHT_TEAL),
        (16.6, 13.8, "词嵌入", f"E  {c.vocab:,} × {c.width}\nB × T × {c.width}", GOLD, WARM),
        (33.2, 17.2, f"{c.layers} 层解码器", f"GQA + SwiGLU\nB × T × {c.width}", BLUE, LIGHT_BLUE),
        (53.2, 13.4, "末端 RMSNorm", f"按最后一维归一化\nB × T × {c.width}", BLUE, LIGHT_BLUE),
        (69.4, 14.0, "词表投影", f"复用嵌入矩阵 E\nB × T × {c.vocab:,}", GOLD, WARM),
        (86.2, 13.8, "生成下个词元", "读取末位置 logits\nTop-k 采样", TEAL, LIGHT_TEAL),
    ]
    for left, width, title, body, border, fill in stages:
        box(ax, left, 48, width, 27, title, body, border, fill)
    transfer(ax, [left+width for left,width,*_ in stages[:-1]],
             [left for left,*_ in stages[1:]], 61.5, MUTED)

    x1 = stages[1][0] + stages[1][1]/2
    x2 = stages[-2][0] + stages[-2][1]/2
    ax.plot([x1, x1, x2], [75, 87, 87], color=GOLD, lw=1.25, ls="--")
    arrow(ax, (x2,87), (x2,75), GOLD, "--")
    text(ax, (x1+x2)/2, 92.5, "输入嵌入与输出投影共享一份参数", 10.5, GOLD, "bold")

    text(ax, 0, 31, "参数分布", 12, INK, "bold", "left")
    embedding_percent = 100*embedding/total
    decoder_percent = 100*decoder/total
    for left, width, color in [(0, embedding_percent, GOLD),
                               (embedding_percent, decoder_percent, BLUE)]:
        ax.add_patch(Rectangle((left, 18.5), width, 7, facecolor=color, edgecolor="none"))
    text(ax, 0, 10.5, f"共享嵌入   {embedding:,}  /  {embedding_percent:.2f}%",
         10.2, GOLD, "bold", "left")
    text(ax, 34, 10.5, f"{c.layers} 层解码器   {decoder:,}  /  {decoder_percent:.2f}%",
         10.2, BLUE, "bold", "left")
    text(ax, 100, 10.5, f"末端 RMSNorm  {norm:,}", 10.2, MUTED, align="right")
    return fig


def residual(ax, start, end, y, upper, symbol, color):
    ax.plot([start, start, end], [y, upper, upper], color=color, lw=1.15, ls="--", zorder=1)
    arrow(ax, (end, upper), (end, y+1.8), color, "--")
    text(ax, (start+end)/2, upper+4, f"残差连接  + {symbol}", 9.6, color)
    ax.scatter(end, y, s=88, facecolor=PAPER, edgecolor=color, linewidth=1.2, zorder=4)
    text(ax, end, y, "+", 9, color, "bold")


def decoder(c, block_params):
    d = c.width // c.heads
    kv = d * c.kv_heads
    fig = canvas(10, "一个解码层如何更新隐藏状态",
                 f"每层含 {block_params:,} 个参数。注意力和前馈各有一条前置 RMSNorm 路径与残差连接。",
                 "来源  model.py 中的 Block.forward  ·  数值为每个位置的特征宽度。线性层均无偏置。")
    ax = drawing(fig)
    for bottom, label, color in [(54, "注意力   /   输入 x", BLUE), (4, "前馈网络   /   输入 h", TEAL)]:
        text(ax, 0, bottom+42, label, 11.5, color, "bold", "left")

    xlim = [(6, 13), (22, 15), (40, 18.5), (61.5, 14), (78.5, 12)]
    attention = [
        ("RMSNorm", f"宽度 {c.width}"),
        ("QKV 投影", f"{c.width} → {c.width+2*kv:,}\n分成 Q、K、V"),
        ("分头与 RoPE", f"Q   {c.heads} × {d}  ·  RoPE\nK   {c.kv_heads} × {d}  ·  RoPE\nV   {c.kv_heads} × {d}"),
        ("因果 GQA", f"每 {c.heads//c.kv_heads} 个 Q 头共享 K/V\n合并为 {c.width} 维"),
        ("输出投影", f"{c.width} → {c.width}"),
    ]
    ffn = [
        ("RMSNorm", f"宽度 {c.width}"),
        ("双路投影", f"{c.width} → {2*c.hidden:,}\n分成 gate、up"),
        ("门控相乘", f"SiLU(gate) × up\n保留 {c.hidden:,} 维"),
        ("向下投影", f"{c.hidden:,} → {c.width}"),
    ]
    for bottom, group, color, fill, before, after in (
        (54, attention, BLUE, LIGHT_BLUE, "x", "h"),
        (4, ffn, TEAL, LIGHT_TEAL, "h", "y"),
    ):
        cols = xlim if before == "x" else [*xlim[:3], (61.5, 29)]
        y = bottom + 14
        for (left, width), (title, body) in zip(cols, group):
            box(ax, left, bottom, width, 28, title, body, color, fill)
        lefts = [left for left,_ in cols]
        rights = [left+width for left,width in cols]
        transfer(ax, [3.3,*rights], [*lefts,93.4], y, color)
        residual(ax, 3.3, 94, y, bottom+35, before, color)
        arrow(ax, (94.6,y), (97.2,y), color)
        text(ax, 1, y, before, 14, color, "bold")
        text(ax, 99, y, after, 14, color, "bold")
    text(ax, 100, 46.5, "注意力输出 h 进入前馈网络", 9.3, MUTED, align="right")
    return fig


def main():
    style()
    plt.rcParams.update({"text.color": INK})
    c = Config()
    head = c.width // c.heads
    kv_width = c.kv_heads * head
    block_params = (
        2*c.width + c.width*(c.width+2*kv_width) + c.width**2 +
        c.width*2*c.hidden + c.hidden*c.width
    )
    amount = (c.vocab*c.width, c.layers*block_params, c.width)
    OUT.mkdir(parents=True, exist_ok=True)
    package = OUT.parent / "小话GPT-模型架构图.zip"
    with ZipFile(package,"w",ZIP_DEFLATED) as bundle:
        for name,fig in [("09-模型整体架构",overall(c,amount)),("10-解码层结构",decoder(c,block_params))]:
            for ext in ("png","svg"):
                target = OUT / f"{name}.{ext}"
                fig.savefig(target, dpi=220, metadata={"Creator":"Xiaohua GPT","Title":name})
                bundle.write(target, target.name)
            plt.close(fig)
    print(package)


if __name__ == "__main__":
    main()
