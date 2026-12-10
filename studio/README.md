# 小话 Studio

面向桌面浏览器的离线对话台。发布产物是 `release/小话对话台.html` 和包含网页、Windows 核显与独显启动器及使用说明的 ZIP。两个启动器共用现有浏览器配置。默认使用 WebGPU，在显卡中常驻权重和滚动 KV 缓存。浏览器没有可用硬件适配器时，工作线程会使用 WebAssembly SIMD。每轮提示和各路回复保留在页面里。顶部输入框可直接并发追问，每一路按自己的历史构造上下文。新会话沿用当前并发路数。

在 `xiaohua-gpt` 目录运行 `python studio/build.py` 可重建发布文件。脚本按正式实验、旧 B300 实验、本地试训的顺序查找最佳权重，也可通过 `--model` 指定项目生成的 .pt 文件。发布页的模型载入器核验已知模型结构、张量尺寸和字节序，直接读取 BF16 数据。

仓库包含编译好的 `kernel.wasm`。若修改 `kernel.c`，先在 `studio` 目录用 Zig 0.14.1 重新编译，再运行打包脚本。

```powershell
zig cc -target wasm32-wasi -mexec-model=reactor -O3 -ffast-math -msimd128 '-Wl,--strip-all' kernel.c -o kernel.wasm
```
