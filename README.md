# 小话 GPT · 25M 中文对话模型

小话 GPT 是一个从随机权重训练的 **25,305,600 参数**中文对话模型。使用单张 NVIDIA B300 完成预训练和对话微调，训练程序耗时 **64 分 31 秒**。正式 BF16 检查点约 **50.63 MB**，可以用 PyTorch 推理，也可以在桌面浏览器里离线聊天。

[下载离线对话台](https://github.com/chenyehuan1234/25M-gpt/releases/latest/download/xiaohua-studio.zip) · [下载权重与分词器](https://github.com/chenyehuan1234/25M-gpt/releases/latest/download/xiaohua-25m-bf16.zip) · [下载完整实验图表](https://github.com/chenyehuan1234/25M-gpt/releases/latest/download/xiaohua-training-figures.zip)

![小话 GPT 正式训练总览](runs/zh25-main-01/figures/report/01-训练总览.png)

## 快速体验

**用浏览器。** 解压离线包，双击 **小话对话台.html**。页面内置正式权重、分词器和推理引擎，打开后即可离线使用。支持 1、2、4、8、16 路并发和各路独立续聊。关闭「追问」后，下次发送会从空白上下文开始。

浏览器提供硬件 WebGPU 时，页面把权重和 KV 缓存留在显卡上，并在 GPU 上采样。其余环境通过 WebAssembly SIMD 在 CPU 上运行。Windows 包内有核显和独显两个启动器，均沿用现有 Edge 配置。切换显卡要完整退出 Edge，再用对应入口打开，实际设备以页面右上角为准。

**用 Python。** 项目使用 Python 3.12。解压权重包后，保持 `best.pt` 和 `tokenizer.json` 在同一目录。以下命令在仓库根目录执行。

```bash
python -m pip install torch tokenizers
python -m zipfile -e xiaohua-25m-bf16.zip runs/zh25-main-01
python chat.py --prompt "你好，我们聊聊天吧。" --details
```

`python chat.py` 进入交互模式，`/new` 重新开始对话。`--eval` 运行一组固定提示。`--sliding-window --max-new 512` 可继续生成超过窗口的回复，推理时使用最近 384 个位置。CUDA 加速需要与本机显卡兼容的 PyTorch 构建。

## 模型结构

![模型从分词到下一词元的整体架构与参数分布](runs/zh25-main-01/figures/report/09-模型整体架构.png)

| 项目 | 配置 |
| --- | --- |
| 参数量 | 25,305,600 |
| 解码器 | 8 层，隐藏宽度 512 |
| 注意力 | GQA，8 个查询头、4 个键值头，头宽 64 |
| 前馈与归一化 | SwiGLU，前馈宽度 1,280，RMSNorm |
| 位置编码与窗口 | RoPE，训练窗口 384 token |
| 词表与输出 | 6,400 词 Byte-Level BPE，嵌入与输出投影共享权重 |
| 推理格式 | PyTorch BF16 检查点，浏览器内置 WebGPU 和 WASM 引擎 |

GQA 减少了 KV 缓存所需的键值头数量，共享嵌入节省了一份词表矩阵。模型使用 MiniMind2-Small 的分词器，模型参数从随机初始化开始训练。浏览器端先按共享提示复用 KV 缓存，再对并发分支做批量解码。

![单个解码层的注意力、SwiGLU 与残差连接](runs/zh25-main-01/figures/report/10-解码层结构.png)

[下载两张架构图的高清 PNG 和矢量 SVG](https://github.com/chenyehuan1234/25M-gpt/releases/latest/download/xiaohua-architecture.zip)

## 正式训练

单张 NVIDIA B300，启动测速选中 CUDA Graph，每步处理 **49,152 个位置**。训练把分词后的语料预加载到显存，使用 BF16 自动混合精度、PyTorch SDPA、融合 AdamW、梯度裁剪和余弦学习率调度。

| 指标 | 预训练 | 对话微调 |
| --- | ---: | ---: |
| 日志记录步数 | 70,620 | 37,168 |
| 累计处理位置 | 3,469,479,936 | 1,826,881,536 |
| 累计监督 token | 3,469,479,936 | 1,130,000,660 |
| 区间吞吐中位数 | 1.407M 位置/秒 | 1.382M 位置/秒 |
| 留出验证交叉熵（nat） | 8.864 → 1.960 | 2.906 → 1.665 |

SFT 一栏使用同一对话留出集，对比微调前后的权重，交叉熵降低 **42.7%**。SFT 的处理位置包含提示和补齐位置，损失只统计助手监督 token。两个阶段的验证语料与预测目标各自独立。

- [预训练收敛](runs/zh25-main-01/figures/report/02-预训练收敛.png) · [SFT 收敛](runs/zh25-main-01/figures/report/03-SFT收敛.png)
- [吞吐与学习率](runs/zh25-main-01/figures/report/04-吞吐与学习率.png) · [B300 批量与显存](runs/zh25-main-01/figures/report/05-B300批量测试.png)
- [SFT 语料构成](runs/zh25-main-01/figures/report/06-SFT语料的长度与构成.png) · [助手监督长度](runs/zh25-main-01/figures/report/07-助手监督长度分布.png) · [Token 用量](runs/zh25-main-01/figures/report/08-Token用量与等效曝光.png)

[正式训练日志](runs/zh25-main-01/metrics.jsonl) · [语料统计与来源快照](runs/zh25-main-01/manifest.json) · [对话样本](runs/zh25-main-01/samples-best.json)

### 实际生成

> **用户**　你好，我们聊聊天吧。
>
> **小话**　你好！很高兴能和你聊天。有什么我可以帮助你的吗？

这是用于验证小参数模型训练流程的实验。回答有时会跑题、重复或提前结束，384-token 窗口也限制了能参与推理的历史长度。链接中的样本保留了表现一般的回答。

## 数据与复现

预训练使用 MiniMind 的 `pretrain_hq.jsonl`。SFT 以 `sft_mini_512.jsonl` 为主，补充 COIG-CQIA 的《十万个为什么》和知乎 9–10 分子集。预处理进行内容哈希去重、固定留出切分与 128/256/384 三档分桶。正式训练额外过滤了 1,015 条训练样本和 7 条验证样本中的教师模型自我介绍。数据下载使用固定版本，校验值和样本数见 [数据清单](runs/zh25-main-01/manifest.json) 和 [过滤记录](runs/zh25-main-01/curation.json)。

**本地试训。** 在已经安装适配显卡的 PyTorch 环境中运行。

```bash
python -m pip install numpy requests tokenizers matplotlib
python prepare.py --sample
python curate.py data/sample
python train.py --seconds 120 --out runs/smoke
python chat.py --model runs/smoke/best.pt
```

**Modal 训练。** 安装并登录 Modal 后，下列命令先提交 CPU 预处理，再启动单卡 B300 实验。每次新实验使用新的 `run-id`。

```bash
python -m pip install modal
modal run modal_data.py
modal run modal_train.py --check
modal run -d modal_train.py --run-id zh25-repro-01 --seconds 3900
python fetch.py --run-id zh25-repro-01
```

已有的 `python run_experiment.py --collect-only` 可收集同账号下的 `zh25-main-01`。通过 `--export-dir` 可指定一个额外备份目录。

**重画图表。** 仅根据日志画损失与吞吐时，可运行 `python figures.py --runs runs/zh25-main-01 --logs-only`。用 `python prepare.py` 和 `python curate.py data/full` 准备正式分词语料后，运行 `python training_report.py` 重建实验图表。运行 `python architecture_figures.py` 重建两张架构图。

## 代码地图

| 路径 | 用途 |
| --- | --- |
| [model.py](model.py)、[train.py](train.py) | 模型定义、预训练与 SFT |
| [prepare.py](prepare.py)、[curate.py](curate.py) | 下载、分词、分桶和语料过滤 |
| [modal_train.py](modal_train.py)、[fetch.py](fetch.py) | Modal 训练与检查点下载 |
| [chat.py](chat.py) | PyTorch 命令行推理 |
| [studio/](studio/) | 离线聊天界面、WebGPU/WASM 推理与导出 |
| [training_report.py](training_report.py) | 正式实验图表 |

## 数据来源与致谢

分词器由 Jingyao Gong 的 MiniMind2-Small 提供，随 Release 发布。上游许可证随下载包附带。 [第三方资源说明](THIRD_PARTY_NOTICES.md)

训练语料来自 [MiniMind 数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset) 和 [COIG-CQIA](https://huggingface.co/datasets/m-a-p/COIG-CQIA)。使用源语料请遵循其各自条款。版本与下载地址记录在 [语料清单](runs/zh25-main-01/manifest.json)。
