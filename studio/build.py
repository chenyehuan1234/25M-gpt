"""Build a self-contained desktop-browser chat page. No runtime installation required."""
import argparse
import base64
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def model_schema(path):
    with zipfile.ZipFile(path) as z:
        meta_path = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        prefix = meta_path[:-len("data.pkl")]
        data = z.read(meta_path)
        cut = next(p for op, arg, p in pickletools.genops(data) if op.name == "BINUNICODE" and arg == "meta")
        header = data[:cut]
        if hashlib.sha256(header).hexdigest() != "7a606e7748f33977541363f55729dd50a01989fe5a072cf32ee8dd8e94743ca4":
            raise ValueError("Expected the Xiaohua GPT 25M BF16 checkpoint layout")
        sizes = [z.getinfo(prefix+f"data/{i}").file_size for i in range(50)]
        if sum(sizes) != 25_305_600 * 2:
            raise ValueError("Checkpoint size does not match the kernel")
        return {"header": list(header), "sizes": sizes}


def pack(path, out):
    raw = path.read_bytes()
    label = "5070 试训 · SFT" if path.parent.name == "smoke" else f"{path.parent.name} · {path.stem}"
    demo_file = HERE / "demo.json"
    demo = json.loads(demo_file.read_text(encoding="utf-8")) if demo_file.exists() else None
    if demo and demo.get("sha256") != hashlib.sha256(raw).hexdigest():
        demo = None
    def json_text(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    def b64(data):
        return base64.b64encode(data).decode("ascii")
    assets = {
        "model-info": ("application/json", json_text({"label": label, "file": path.name})),
        "tokenizer": ("application/json", json_text(json.loads((path.parent/"tokenizer.json").read_text(encoding="utf-8")))),
        "schema": ("application/json", json_text(model_schema(path))),
        "example": ("application/json", json_text(demo)),
        "wasm": ("application/octet-stream", b64((HERE/"kernel.wasm").read_bytes())),
        "weights": ("application/octet-stream", b64(raw)),
        "worker": ("text/plain", "\n".join((HERE/name).read_text(encoding="utf-8") for name in ("gpu.js","engine.js"))),
        "ui": ("text/javascript", (HERE/"app.js").read_text(encoding="utf-8")),
    }
    markup = (HERE/"interface.html").read_text(encoding="utf-8")
    css = (HERE/"style.css").read_text(encoding="utf-8")
    scripts = "\n".join(f'<script id="{key}" type="{mime}">{text}</script>' for key,(mime,text) in assets.items())
    page = markup.replace("/* STUDIO_STYLE */",css).replace("<!-- STUDIO_ASSETS -->",scripts)
    out.mkdir(parents=True,exist_ok=True)
    target = out/"小话对话台.html"
    target.write_text(page,encoding="utf-8")
    launcher_template = (HERE/"launch_edge.cmd.in").read_text(encoding="utf-8")
    launchers = {
        "核显启动.cmd": "--use-webgpu-power-preference=force-low-power",
        "优先独显启动.cmd": "--force-high-performance-gpu",
    }
    for name, switch in launchers.items():
        content = launcher_template.replace("@STUDIO_GPU_SWITCH@", switch)
        (out/name).write_bytes(content.replace("\n", "\r\n").encode("utf-8"))
    with zipfile.ZipFile(out/"小话对话台.zip","w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.write(target,target.name)
        for name in launchers:
            z.write(out/name, name)
        z.write(HERE/"使用说明.txt","使用说明.txt")
        for name in ("THIRD_PARTY_NOTICES.md", "licenses/MiniMind-Apache-2.0.txt"):
            z.write(PROJECT/name, name)
    print(target, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path,default=HERE/"release")
    args=parser.parse_args()
    candidates=[PROJECT/"runs"/n/"best.pt" for n in ("zh25-main-01","b300","smoke")]
    path=args.model or next((p for p in candidates if p.is_file()),None)
    if path is None:
        parser.error("Pass --model with a project checkpoint")
    pack(path,args.out)
