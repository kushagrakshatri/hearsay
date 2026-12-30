#!/usr/bin/env python3
"""Turnkey RunPod A100 LoRA trainer for LiquidAI/LFM3-Audio-2B Wispr-bar cleanup.

Follows Liquid AI's verified `lfm3_audio_sft_with_transformers.ipynb` recipe:
  - Base model: AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True)
  - LoRA: r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
          target_modules=r"model\\.language_model\\..*\\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)"
          (audio encoder + projector completely frozen!)
  - Exact assistant-only loss masking (-100 up to `<|im_start|>assistant\\n`)
  - Optional automatic BEFORE / AFTER held-out cleanup evaluation on eval_data/manifest.jsonl
  - BF16 merge_and_unload() export ready for export_gguf.sh
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prompts  # noqa: E402
import eval_cleanup  # noqa: E402

DEFAULT_MODEL_ID = "LiquidAI/LFM3-Audio-2B"
LORA_TARGET_REGEX = (
    r"model\.language_model\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_subsequence(seq: list[int], pattern: list[int]) -> int:
    """Returns the start index of the LAST occurrence of `pattern` in `seq`, or -1."""
    plen = len(pattern)
    if plen == 0 or plen > len(seq):
        return -1
    for i in range(len(seq) - plen, -1, -1):
        if seq[i : i + plen] == pattern:
            return i
    return -1


@dataclass
class AudioCleanupCollator:
    processor: Any
    assistant_header_ids: list[int]
    pad_token_id: int

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import librosa
        import torch

        conversations = []
        for ex in batch:
            wav_path = ex["audio_path"]
            audio_arr, _ = librosa.load(wav_path, sr=16000, mono=True)
            sys_prompt = ex.get("system_prompt") or prompts.full_system_prompt(
                ex["style"],
                dictionary=ex.get("dictionary") or (),
                screen_names=ex.get("screen_names") or (),
            )
            conversations.append(
                [
                    {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                    {"role": "user", "content": [{"type": "audio", "audio": audio_arr}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ex["target"]}]},
                ]
            )

        inputs = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )

        input_ids: torch.Tensor = inputs["input_ids"]
        labels = input_ids.clone()
        labels[labels == self.pad_token_id] = -100

        header_len = len(self.assistant_header_ids)
        for row_idx in range(input_ids.size(0)):
            seq = input_ids[row_idx].tolist()
            pos = find_subsequence(seq, self.assistant_header_ids)
            if pos < 0:
                raise RuntimeError(
                    "Could not locate '<|im_start|>assistant\\n' header in tokenized batch; "
                    "check tokenizer / chat template alignment."
                )
            # Mask everything up to and including `<|im_start|>assistant\n`
            labels[row_idx, : pos + header_len] = -100

        inputs["labels"] = labels
        return inputs


def evaluate_hf_model(
    model: Any,
    processor: Any,
    eval_cases: list[dict[str, Any]],
    out_json: Path,
    tag: str,
) -> dict[str, Any]:
    """Runs greedy HF generation on held-out eval_data/manifest.jsonl using exact prompts.py."""
    import librosa
    import time
    import torch

    model.eval()
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for idx, case in enumerate(eval_cases, start=1):
            audio_arr, _ = librosa.load(case["wav"], sr=16000, mono=True)
            sys_prompt = prompts.full_system_prompt(
                case["style"],
                dictionary=case.get("dictionary") or (),
                screen_names=case.get("screen_names") or (),
            )
            conv = [
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {"role": "user", "content": [{"type": "audio", "audio": audio_arr}]},
            ]
            inputs = processor.apply_chat_template(
                conv,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            prompt_len = inputs["input_ids"].shape[1]
            max_new = prompts.max_tokens_for(len(audio_arr))

            t0 = time.perf_counter()
            gen_out = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new,
                suppress_mixed=True,
                suppress_audio_out=True,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
            new_tokens = seqs[0, prompt_len:]
            raw = processor.decode(new_tokens, skip_special_tokens=True).strip()
            hyp = prompts.post_process(raw, case["style"])
            sc = eval_cleanup.score_case(case, hyp)
            records.append(
                {
                    **case,
                    "system_prompt": sys_prompt,
                    "raw_hyp": raw,
                    "hyp": hyp,
                    "wall_ms": wall_ms,
                    "scores": sc,
                }
            )
            if idx % 10 == 0 or idx == len(eval_cases):
                print(f"  [{tag} {idx:2d}/{len(eval_cases)}] {case['id']} WER={sc['wer']:.2f}", flush=True)

    summary = eval_cleanup.summarize(records)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"tag": tag, "summary": summary, "cases": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n--- {tag} EVAL SCORECARD ---")
    eval_cleanup.print_scorecard(summary, records)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--eval-manifest", type=Path, default=SCRIPT_DIR / "eval_data/manifest.jsonl")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.08)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-before-after", action="store_true", help="Run BF16 eval before and after LoRA SFT")
    ap.add_argument("--skip-merge", action="store_true", help="Keep adapter only without BF16 merge_and_unload")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForMultimodalLM,
        AutoProcessor,
        Trainer,
        TrainingArguments,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(args.train_manifest)
    if not train_rows:
        raise ValueError(f"Empty training manifest: {args.train_manifest}")
    eval_rows = load_jsonl(args.eval_manifest) if args.eval_manifest.exists() else []

    print(f"Loading processor & base model: {args.model_id} (bfloat16)...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")

    before_summary: dict[str, Any] | None = None
    before_path = args.output_dir / "eval_before.json"
    if args.eval_before_after and eval_rows:
        if before_path.exists():
            print(f"Reusing existing BEFORE eval: {before_path}", flush=True)
            before_summary = json.loads(before_path.read_text(encoding="utf-8")).get("summary")
        else:
            before_summary = evaluate_hf_model(
                model, processor, eval_rows, before_path, tag="BEFORE"
            )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_REGEX,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Safety assertion: audio encoder & projector MUST stay 100% frozen
    non_lm_trainable = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and "language_model" not in name
    ]
    if non_lm_trainable:
        raise RuntimeError(f"Unexpected trainable non-LM parameters: {non_lm_trainable[:10]}")

    tokenizer = processor.tokenizer
    assistant_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collator = AudioCleanupCollator(
        processor=processor,
        assistant_header_ids=assistant_header_ids,
        pad_token_id=pad_token_id,
    )

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.items[idx]

    steps_per_epoch = max(1, len(train_rows) // max(1, args.batch_size * args.grad_accum))
    warmup_steps = max(5, int(steps_per_epoch * args.epochs * args.warmup_ratio))

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=args.logging_steps,
        save_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_rows),
        data_collator=collator,
    )

    print(f"Starting LoRA SFT on {len(train_rows)} examples for {args.epochs} epochs...", flush=True)
    trainer.train()

    adapter_dir = args.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter to {adapter_dir}", flush=True)

    if args.eval_before_after and eval_rows:
        after_summary = evaluate_hf_model(
            model, processor, eval_rows, args.output_dir / "eval_after.json", tag="AFTER"
        )
        if before_summary:
            print("\n=== BEFORE vs AFTER DELTA ===")
            for k in (
                "overall_clean_wer",
                "filler_strip_rate",
                "self_correction_pass_rate",
                "name_recall",
                "distractor_hallucinations",
                "meaning_preservation_rate",
                "no_chat_pass_rate",
            ):
                print(f"  {k:28s}: {before_summary[k]} -> {after_summary[k]}")

    if not args.skip_merge:
        merged_dir = args.output_dir / "merged_bf16"
        print(f"Merging LoRA into BF16 checkpoint at {merged_dir}...", flush=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        # Preserve original model config/chat files if model_id is a local directory
        local_src = Path(args.model_id)
        if local_src.is_dir():
            for fname in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json"):
                src_f = local_src / fname
                dst_f = merged_dir / fname
                if src_f.exists() and not dst_f.exists():
                    shutil.copy2(src_f, dst_f)
        print(f"Merged BF16 model ready for GGUF export: {merged_dir}", flush=True)

    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.exit(main())
