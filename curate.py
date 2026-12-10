"""Identify SFT rows containing teacher self-introductions in supervised text."""
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def curate(root):
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    phrases = ["我是Qwen", "我叫Qwen", "我的全名是Qwen", "我是通义千问", "我是由阿里云",
               "我是阿里云", "由阿里云开发的AI助手", "是阿里云推出的一种超大规模语言模型",
               "我是ChatGPT", "我是由OpenAI", "作为ChatGPT"]
    patterns = [np.asarray(tok.encode(s, add_special_tokens=False).ids, dtype="<i2").tobytes() for s in phrases]
    pattern = re.compile(b"|".join(re.escape(x) for x in patterns))
    report = {}
    for path in sorted(root.glob("sft-*.bin")):
        width = int(path.stem.rsplit("-", 1)[1]) + 1
        excluded = []
        offset = 0
        with path.open("rb") as f:
            while chunk := f.read(16384 * 2 * width):
                for m in pattern.finditer(chunk):
                    row = m.start() // (width * 2)
                    if m.start() % 2 == 0 and (m.end()-1) // (width * 2) == row:
                        excluded.append(offset + row)
                offset += len(chunk) // (width * 2)
        excluded = np.unique(np.asarray(excluded, dtype=np.int32))
        np.save(root / (path.stem + "-exclude.npy"), excluded)
        report[path.stem] = {"excluded": len(excluded), "kept": offset - len(excluded)}
    (root / "curation.json").write_text(json.dumps(report, indent=2))
    print("teacher_self_introductions", report, flush=True)


if __name__ == "__main__":
    import sys
    curate(Path(sys.argv[1]))
