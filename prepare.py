"""Download pinned corpora on CPU and tokenize before allocating a training GPU."""
import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MINIMIND = "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/cf95b1bc2fc90c32d3b5455f627a20bc43fd3db7/"
CQIA = "https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/8b55868c6168adf86c30e7ca0f782cca1c514297/"
TOKENIZER = "https://huggingface.co/jingyaogong/MiniMind2-Small/resolve/8c0c0de640cd532fee03d329b95a58c56591b5bc/tokenizer.json"
FILES = {
    "tokenizer.json": (TOKENIZER, "d98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4"),
    "pretrain_hq.jsonl": (MINIMIND + "pretrain_hq.jsonl", "9801b0d2210c61c2e4bc130f6dc4b3c870698a88d04af8f103c23dd5f0ce2440"),
    "sft_mini_512.jsonl": (MINIMIND + "sft_mini_512.jsonl", "475039fa9b80ad365bc23d837b1a7695c7c680d950713a91359621fbb7607852"),
    "10why_final.jsonl": (CQIA + "wiki/10why_final.jsonl", None),
    "zhihu_score9.jsonl": (CQIA + "zhihu/zhihu_score9.0-10_clean_v10.jsonl", None),
}
BUCKETS = (128, 256, 384)
HAN = re.compile(r"[\u3400-\u9fff]")


def download(args):
    root, name, sample = args
    url, digest = FILES[name]
    short = sample and name in ("pretrain_hq.jsonl", "sft_mini_512.jsonl")
    path = root / (("sample-" if short else "") + name)
    if path.exists():
        with path.open("rb") as f:
            if short or not digest or hashlib.file_digest(f, "sha256").hexdigest() == digest:
                return path
    partial = path.with_suffix(".part")
    headers = {"Range": "bytes=0-4194303"} if short else {}
    for attempt in range(4):
        try:
            with requests.get(url + "?download=true", headers=headers, stream=True, timeout=(20, 75)) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    if short:
                        buf = response.raw.read(4194304)
                        out.write(buf[:buf.rindex(b"\n") + 1])
                    else:
                        for chunk in response.iter_content(2**20):
                            out.write(chunk)
            if digest and not short:
                with partial.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError(f"checksum mismatch for {name}")
            partial.replace(path)
            return path
        except (OSError, ValueError, requests.RequestException):
            if attempt == 3:
                raise


def acceptable(text):
    return isinstance(text, str) and 2 <= len(text) <= 8000 and "\ufffd" not in text and HAN.search(text)


def pairs(row):
    if "conversations" in row:
        turns = row["conversations"]
    else:
        question = "\n".join(x for x in (row.get("instruction"), row.get("input")) if x)
        turns = [{"role": "user", "content": question}, {"role": "assistant", "content": row.get("output")}]
    history = []
    for turn in turns:
        role, msg = turn.get("role"), turn.get("content")
        expected = "user" if len(history) % 2 == 0 else "assistant"
        if role == "system" and not history:
            continue
        if role != expected or not isinstance(msg, str) or not msg.strip() or "<|" in msg:
            break
        history.append(msg.strip())
    return history[:len(history) // 2 * 2]


def role_prefix(tok, role):
    return tok.encode("<|im_start|>" + role + "\n", add_special_tokens=False).ids


def encode_file(path, kind, tok, streams, seen):
    counts = Counter()
    eos = tok.token_to_id("<|im_end|>")
    user, assistant = (role_prefix(tok, role) for role in ("user", "assistant"))
    with path.open("rb") as f:
        while lines := list(islice(f, 512)):
            records, keys, texts = [], [], []
            for line in lines:
                row = json.loads(line)
                parts = [row["text"].strip()] if kind == "pt" else pairs(row)
                counts["source_rows"] += 1
                if not parts or not acceptable("".join(parts)):
                    continue
                key = hashlib.blake2b("\0".join(parts).encode(), digest_size=8).digest()
                if key in seen:
                    continue
                seen.add(key)
                records.append(len(parts))
                keys.append(key)
                texts.extend(parts)
            encoded = iter(tok.encode_batch(texts, add_special_tokens=False))
            buffers = {}
            for size, key in zip(records, keys):
                parts = [next(encoded).ids for _ in range(size)]
                split = "val" if int.from_bytes(key, "little") % 100 == 0 else "train"
                if kind == "pt":
                    ids = parts[0]
                    if ids[-1:] != [eos]:
                        ids.append(eos)
                    counts[split + "_tokens"] += len(ids)
                    buffers.setdefault(f"pt-{split}", []).extend(ids)
                else:
                    # Keep complete answers and retain previous turns when they fit.
                    history, saved = [], []
                    for q, a in zip(parts[::2], parts[1::2]):
                        masked = [-i - 1 for i in user + q + [eos] + assistant]
                        turn = masked + a + [eos]
                        if len(history) + len(turn) > BUCKETS[-1] + 1:
                            if history:
                                saved.append(history)
                            history = []
                        if len(turn) <= BUCKETS[-1] + 1:
                            history.extend(turn)
                    if history:
                        saved.append(history)
                    for seq in saved:
                        length = next(b for b in BUCKETS if len(seq) <= b + 1)
                        counts[split + "_tokens"] += len(seq)
                        counts[split + "_targets"] += sum(i >= 0 for i in seq)
                        counts[split + "_examples"] += 1
                        seq.extend([-1] * (length + 1 - len(seq)))
                        buffers.setdefault(f"sft-{split}-{length}", []).extend(seq)
            for name, values in buffers.items():
                streams[name].write(np.asarray(values, dtype="<i2").tobytes())
    print(path.name, dict(counts), flush=True)
    return dict(counts)


def prepare(raw, output, sample=False):
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        paths = list(pool.map(download, [(raw, name, sample) for name in FILES]))
    tok = Tokenizer.from_file(str(paths[0]))
    assert tok.get_vocab_size() == 6400
    with tempfile.TemporaryDirectory(dir=output) as tmp, ExitStack() as stack:
        tmp = Path(tmp)
        names = [n for split in ("train", "val") for n in [f"pt-{split}", *(f"sft-{split}-{b}" for b in BUCKETS)]]
        streams = {n: stack.enter_context((tmp / (n + ".bin")).open("wb")) for n in names}
        seen = set()
        stats = {p.name: encode_file(p, "pt" if i == 0 else "sft", tok, streams, seen) for i, p in enumerate(paths[1:])}
        stack.close()
        (tmp / "tokenizer.json").write_bytes(paths[0].read_bytes())
        (tmp / "manifest.json").write_text(json.dumps({"sample": sample, "sources": FILES, "stats": stats}, indent=2))
        for p in sorted(tmp.iterdir(), key=lambda p: p.name == "manifest.json"):
            p.replace(output / p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(ROOT / "data", args.output or ROOT / "data" / ("sample" if args.sample else "full"), args.sample)
