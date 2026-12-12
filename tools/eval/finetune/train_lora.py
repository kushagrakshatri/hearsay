#!/usr/bin/env python3
"""Step 2 (pod, GPU): LoRA fine-tune of a Qwen3 model on the SFT set; loss on the answer only.

Prompt = the app's CHATML_NO_THINK format with LlmCleaner.ZERO_SHOT_SYSTEM (see build_sft.prompt), so the model drops into
the app's existing zero-shot cleanup path with a ~20-token cached prefix. Saves the adapter and a merged bf16 model.

  train_lora.py --base Qwen/Qwen3-0.6B --data sft/ --out run/ [--epochs 2 --lr 2e-4 --r 32]
"""
import argparse, json, math, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft import prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B"); ap.add_argument("--data", default="sft"); ap.add_argument("--out", default="run")
    ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    def enc(r):
        p = tok(prompt(r["input"], r.get("vocab")), add_special_tokens=False)["input_ids"]
        c = tok(r["target"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = (p + c)[: a.max_len]
        return ids, ([-100] * len(p) + c)[: a.max_len]
    train = [enc(json.loads(l)) for l in open(os.path.join(a.data, "train.jsonl"))]
    val = [enc(json.loads(l)) for l in open(os.path.join(a.data, "val.jsonl"))]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def batch(rows):
        n = max(len(i) for i, _ in rows)
        ids = torch.tensor([i + [pad] * (n - len(i)) for i, _ in rows]).cuda()
        lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in rows]).cuda()
        att = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in rows]).cuda()
        return ids, lab, att

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.bs * a.epochs)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    rnd = random.Random(0); log = []

    def evaluate():
        model.eval(); tot = n = 0
        with torch.no_grad():
            for k in range(0, len(val), a.bs):
                ids, lab, att = batch(val[k:k + a.bs])
                out = model(input_ids=ids, attention_mask=att, labels=lab)
                m = (lab[:, 1:] != -100).sum().item(); tot += out.loss.item() * m; n += m
        model.train(); return tot / max(n, 1)

    model.train(); step = 0; t0 = time.time()
    while step < steps:
        order = list(range(len(train)))
        rnd.shuffle(order)
        # length-bucketed batches for speed
        chunks = [order[k:k + a.bs * 50] for k in range(0, len(order), a.bs * 50)]
        bl = []
        for c in chunks:
            c = sorted(c, key=lambda i: len(train[i][0]))
            bl += [c[k:k + a.bs] for k in range(0, len(c), a.bs)]
        rnd.shuffle(bl)
        for b in bl:
            if step >= steps: break
            ids, lab, att = batch([train[i] for i in b])
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 25 == 0: print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 200 == 0 or step == steps:
                v = evaluate(); log.append(dict(step=step, val_loss=v)); print(f"  val_loss {v:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    merged = model.merge_and_unload()
    merged.save_pretrained(os.path.join(a.out, "merged"), safe_serialization=True)
    tok.save_pretrained(os.path.join(a.out, "merged"))
    json.dump(dict(args=vars(a), log=log, train=len(train), val=len(val), seconds=round(time.time() - t0)),
              open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
