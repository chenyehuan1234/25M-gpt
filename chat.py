"""Use the exported weights locally. No network required."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT


@torch.inference_mode()
def generate(model, tok, question, history=(), max_new=112, temperature=.65, seed=42, sliding_window=False):
    device = next(model.parameters()).device
    eos = tok.token_to_id("<|im_end|>")
    def encode(s):
        return tok.encode(s.replace("<|", "＜|"), add_special_tokens=False).ids
    def prefix(role):
        return tok.encode("<|im_start|>" + role + "\n", add_special_tokens=False).ids
    u, a = prefix("user"), prefix("assistant")
    room = model.config.context
    reserve = min(max_new, room // 2)
    prompt = u + encode(question)[-(room - len(u) - len(a) - reserve - 1):] + [eos] + a
    for q, reply in reversed(history):
        prev = u + encode(q) + [eos] + a + encode(reply) + [eos]
        if len(prev) + len(prompt) + reserve > room:
            break
        prompt = prev + prompt
    ids = torch.tensor([prompt], device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    generated = []
    control = [i for i in tok.get_added_tokens_decoder() if i != eos]
    limit = max_new if sliding_window else min(max_new, room - len(prompt))
    finish = "max_new" if limit == max_new else "context_limit"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for _ in range(limit):
            logits = model(ids, last=True)[0, -1].float()
            logits[control] = -float("inf")
            if temperature == 0:
                nxt = logits.argmax().reshape(1)
            else:
                values, idx = torch.topk(logits, 32)
                nxt = idx[torch.multinomial((values / temperature).softmax(-1), 1, generator=rng)]
            token = int(nxt.item())
            if token == eos:
                finish = "eos"
                break
            generated.append(token)
            ids = torch.cat([ids, nxt.view(1, 1)], dim=1)[:, -room:]
    return {"text": tok.decode(generated), "prompt_tokens": len(prompt),
            "generated_tokens": len(generated), "finish": finish, "context": room,
            "sliding_window": sliding_window}


def answer(model, tok, question, history=(), max_new=112, temperature=.65, seed=42, sliding_window=False):
    return generate(model, tok, question, history, max_new, temperature, seed, sliding_window)["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--max-new", type=int, default=112)
    parser.add_argument("--temperature", type=float, default=.65)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sliding-window", action="store_true", help="Continue with the latest context window")
    parser.add_argument("--details", action="store_true", help="Print token counts and stop reason with --prompt")
    args = parser.parse_args()
    if args.max_new <= 0 or args.temperature < 0:
        parser.error("max-new must be positive and temperature must be nonnegative")
    if args.model is None:
        runs = Path(__file__).resolve().parent / "runs"
        choices = [runs/name/"best.pt" for name in ("zh25-main-01", "b300", "smoke")]
        args.model = next((p for p in choices if p.is_file()), None)
        if args.model is None:
            parser.error("Supply a saved checkpoint with --model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = GPT.load(args.model, device)
    tok = Tokenizer.from_file(str(args.model.parent / "tokenizer.json"))
    def reply(q, history=()):
        return answer(model, tok, q, history, args.max_new, args.temperature, args.seed, args.sliding_window)
    if args.eval:
        prompts = ["你好，我们聊聊天吧。", "我下班回家很累，晚饭想吃点简单的，有什么建议？",
                   "朋友要搬家了，帮我写一句简短的祝福。", "为什么冬天呼出的气有时像白雾？",
                   "我养了一只橘猫，给它起两个名字。", "我最近学骑自行车总怕摔，怎么练比较好？"]
        results = [{"question": q, "answer": reply(q)} for q in prompts]
        followup = "给第二个名字写一句介绍。"
        results.append({"question": followup, "after": prompts[4],
                        "answer": reply(followup, [(prompts[4], results[4]["answer"])])})
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif args.prompt:
        result = generate(model, tok, args.prompt, max_new=args.max_new, temperature=args.temperature,
                          seed=args.seed, sliding_window=args.sliding_window)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.details else result["text"])
    else:
        history = []
        print("当前权重", args.model)
        print("输入 /new 清空对话，/quit 退出。")
        while True:
            try:
                q = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q == "/quit":
                break
            if q == "/new":
                history.clear()
            elif q:
                response = reply(q, history)
                print("小话 >", response)
                history.append((q, response))


if __name__ == "__main__":
    main()
