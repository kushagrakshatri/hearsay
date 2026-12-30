#!/usr/bin/env python3
"""Unified v3 hard ship-gate evaluator for LFM3-Audio-2B cleanup GGUF models.

Evaluates a candidate LFM3-Audio-2B GGUF via llama-server (Metal `--ngl 99` on Mac
or CPU `--ngl 0`) on BOTH:
  1. The 62-case held-out cleanup suite (`eval_data/manifest.jsonl`)
  2. The 56 real human clips (`audio_manifest.json`, POLISHED prompt + screen_names=item["names"])
  3. Optional `--user-eval-manifest` (e.g. 30% held-out clips from `--user-recordings-zip`)

Also supports `--compare-only` mode on precomputed JSON files so `base`, `v1`, `v2`,
and any candidate can be audited against all hard ship gates without re-running inference.

Exits 0 ONLY if all v3 ship gates pass for the target model, else 1.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_cleanup  # noqa: E402
import prompts  # noqa: E402

DEFAULT_SHOOTOUT_DIR = Path("/Users/kushagrakshatri/hearsay-shootout")
DEFAULT_LLAMA_SERVER = str(DEFAULT_SHOOTOUT_DIR / "llama-bin/llama-b13597/llama-server")
DEFAULT_MMPROJ = str(DEFAULT_SHOOTOUT_DIR / "models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf")
DEFAULT_CLEANUP_MANIFEST = SCRIPT_DIR / "eval_data/manifest.jsonl"
DEFAULT_REAL56_MANIFEST = DEFAULT_SHOOTOUT_DIR / "audio_manifest.json"

DEFAULT_BASE_62 = DEFAULT_SHOOTOUT_DIR / "results_base_on_62.json"
DEFAULT_V1_62 = DEFAULT_SHOOTOUT_DIR / "finetuned_v1/results_v1_on_62.json"
DEFAULT_V2_62 = DEFAULT_SHOOTOUT_DIR / "finetuned_v2/results_v2_on_62.json"
DEFAULT_REAL56_BASELINES = DEFAULT_SHOOTOUT_DIR / "real56_base_vs_v1_vs_v2.json"

# Explicit v3 Hard Ship Gates
GATES: list[tuple[str, str, str, float]] = [
    # (gate_name, metric_key, op, threshold)
    ("real56_overall_wer", "real56_overall_wer", "<=", 0.158),
    ("real56_cv_names_wer", "real56_cv_names_wer", "<=", 0.060),
    ("real56_cv_indian_wer", "real56_cv_indian_wer", "<=", 0.175),
    ("cleanup_overall_wer", "cleanup_overall_wer", "<=", 0.050),
    ("restarts_pass_rate", "restarts_pass_rate", ">=", 0.875),
    ("restarts_wer", "restarts_wer", "<=", 0.080),
    ("name_recall", "name_recall", ">=", 0.900),
    ("distractor_hallucinations", "distractor_hallucinations", "==", 0.0),
    ("multi_sentence_punct_f1", "multi_sentence_punct_f1", ">=", 0.950),
    ("overall_punct_f1", "overall_punct_f1", ">=", 0.910),
    ("no_chat_pass_rate", "no_chat_pass_rate", "==", 1.0),
]


_INTERNAL_PUNCT_RE = re.compile(r"[.,?!;:]")
_EXPLICIT_FILLER_RE = re.compile(r"\b(?:uh|um|uhm|er|erm|you know|basically)\b", re.I)
_WORD_LIKE_RE = re.compile(r"\blike\b", re.I)


def has_zero_internal_punct(text: str, min_words: int = 15) -> bool:
    """Returns True if `text` has >`min_words` words and zero internal [.,?!;:] before the final char."""
    s = (text or "").strip()
    if len(s.split()) <= min_words:
        return False
    body = s[:-1] if len(s) > 1 else ""
    return _INTERNAL_PUNCT_RE.search(body) is None


def has_filler_leak(hyp: str, target: str = "") -> bool:
    """Returns True if `hyp` leaks spoken fillers absent from `target`.

    Flags:
      - explicit fillers: uh, um, uhm, er, erm, you know, basically (when absent from target)
      - mid-clause filler 'like' when 'like' is absent from target
    """
    h = (hyp or "").strip()
    t = (target or "").strip()
    if not h:
        return False
    for m in _EXPLICIT_FILLER_RE.finditer(h):
        tok = m.group(0)
        if not re.search(r"\b" + re.escape(tok) + r"\b", t, re.I):
            return True
    if not _WORD_LIKE_RE.search(t):
        words = re.findall(r"[a-z']+", h.lower())
        for idx, w in enumerate(words):
            if w == "like" and 0 < idx < len(words) - 1:
                return True
    return False


def score_user_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes real-speech user-eval metrics on a list of {target/ref, hyp, ...} records."""
    if not records:
        return {
            "n": 0,
            "mean_wer": 0.0,
            "word_weighted_wer": 0.0,
            "mean_punct_f1": 0.0,
            "long_clip_zero_punct_count": 0,
            "filler_leak_count": 0,
        }
    total_wer = 0.0
    total_pf1 = 0.0
    total_edits = 0
    total_ref_words = 0
    zero_punct_count = 0
    filler_leak_count = 0
    scored_cases: list[dict[str, Any]] = []

    for rec in records:
        target = (rec.get("target") or rec.get("ref") or "").strip()
        hyp = (rec.get("hyp") or "").strip()
        edits, ref_len = eval_cleanup.compute_word_errors(target, hyp)
        w = (edits / ref_len) if ref_len > 0 else (0.0 if edits == 0 else 1.0)
        pf1 = eval_cleanup.compute_punct_f1(target, hyp)
        zero_punct = has_zero_internal_punct(hyp, min_words=15)
        filler_leak = has_filler_leak(hyp, target)

        total_wer += w
        total_pf1 += pf1
        total_edits += edits
        total_ref_words += ref_len
        if zero_punct:
            zero_punct_count += 1
        if filler_leak:
            filler_leak_count += 1

        scored_cases.append(
            {
                **rec,
                "wer": round(w, 4),
                "punct_f1": round(pf1, 4),
                "word_edits": edits,
                "ref_words": ref_len,
                "long_clip_zero_punct": zero_punct,
                "filler_leak": filler_leak,
            }
        )

    n = len(records)
    ww_wer = (total_edits / total_ref_words) if total_ref_words > 0 else 0.0
    wall_vals = [float(r["wall_ms"]) for r in records if r.get("wall_ms") is not None]
    out: dict[str, Any] = {
        "n": n,
        "mean_wer": round(total_wer / n, 4),
        "word_weighted_wer": round(ww_wer, 4),
        "mean_punct_f1": round(total_pf1 / n, 4),
        "long_clip_zero_punct_count": zero_punct_count,
        "filler_leak_count": filler_leak_count,
        "total_ref_words": total_ref_words,
        "cases": scored_cases,
    }
    if wall_vals:
        out["mean_wall_ms"] = round(sum(wall_vals) / len(wall_vals), 1)
    return out


def compare_user_eval_json(
    comparison_json: Path,
    gold_manifest: Path,
    model_keys: tuple[str, ...] = ("base", "v1", "v2", "v3"),
) -> dict[str, dict[str, Any]]:
    """Scores precomputed multi-model predictions (e.g. kush40_comparison.json) against gold JSONL."""
    comp_items = json.loads(comparison_json.read_text(encoding="utf-8"))
    comp_by_id = {str(item["id"]): item for item in comp_items}
    gold_cases = [
        json.loads(line)
        for line in gold_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results: dict[str, dict[str, Any]] = {}
    for key in model_keys:
        if not any(key in comp_by_id.get(str(g["id"]), {}) for g in gold_cases):
            continue
        recs: list[dict[str, Any]] = []
        for g in gold_cases:
            cid = str(g["id"])
            c = comp_by_id.get(cid)
            if c is None or key not in c:
                continue
            recs.append(
                {
                    "id": cid,
                    "target": g.get("target") or g.get("ref") or "",
                    "hyp": c[key],
                    "dur": g.get("dur"),
                    "app": g.get("app"),
                }
            )
        results[key] = score_user_eval_records(recs)
    return results


def print_user_eval_comparison_table(
    user_results: dict[str, dict[str, Any]],
    manifest_label: str = "",
) -> None:
    """Prints a side-by-side real-speech user-eval table across models."""
    if not user_results:
        return
    labels = list(user_results.keys())
    first_n = user_results[labels[0]]["n"]
    col_w = 14
    header_cols = "".join(f"{lbl:>{col_w}s}" for lbl in labels)
    sep_len = 32 + col_w * len(labels)

    title = f"REAL-SPEECH USER EVAL COMPARISON (n={first_n})"
    if manifest_label:
        title += f" — {manifest_label}"
    print("\n" + "=" * sep_len)
    print(title)
    print("=" * sep_len)
    print(f"{'Metric':32s}{header_cols}")
    print("-" * sep_len)

    rows = [
        ("mean_wer", lambda r: f"{r['mean_wer'] * 100:.2f}%"),
        ("word_weighted_wer", lambda r: f"{r['word_weighted_wer'] * 100:.2f}%"),
        ("mean_punct_f1", lambda r: f"{r['mean_punct_f1'] * 100:.2f}%"),
        ("long_clip_zero_punct_count", lambda r: f"{r['long_clip_zero_punct_count']}/{r['n']}"),
        ("filler_leak_count", lambda r: f"{r['filler_leak_count']}/{r['n']}"),
    ]
    for metric_name, fmt in rows:
        cells = "".join(f"{fmt(user_results[lbl]):>{col_w}s}" for lbl in labels)
        print(f"{metric_name:32s}{cells}")
    print("=" * sep_len)


def summarize_real56(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes unweighted and word-weighted WER overall and per bucket for the 56 real clips."""
    if not records:
        return {}
    by_bucket: dict[str, list[float]] = {}
    total_edits = 0
    total_ref_words = 0
    for rec in records:
        by_bucket.setdefault(rec["bucket"], []).append(float(rec["wer"]))
        ref = rec.get("ref")
        hyp = rec.get("hyp")
        if ref is not None and hyp is not None:
            edits, ref_len = eval_cleanup.compute_word_errors(ref, hyp)
            total_edits += edits
            total_ref_words += ref_len
        elif ref is not None:
            ref_len = len(eval_cleanup.norm_words(ref))
            total_edits += round(float(rec["wer"]) * ref_len)
            total_ref_words += ref_len
    overall = sum(float(rec["wer"]) for rec in records) / len(records)
    ww_wer = (total_edits / total_ref_words) if total_ref_words > 0 else overall
    bucket_means = {
        b: round(sum(ws) / len(ws), 4) for b, ws in sorted(by_bucket.items())
    }
    return {
        "n": len(records),
        "overall_wer": round(overall, 4),
        "word_weighted_wer": round(ww_wer, 4),
        "total_ref_words": total_ref_words,
        "by_bucket": bucket_means,
    }


def extract_metrics(
    cleanup_payload: dict[str, Any] | None,
    real56_records: list[dict[str, Any]] | dict[str, Any] | None,
) -> dict[str, Any]:
    """Extracts the unified flat metric dictionary checked by the v3 ship gates."""
    m: dict[str, Any] = {}
    if real56_records is not None:
        if isinstance(real56_records, dict) and "records" in real56_records:
            r56 = summarize_real56(real56_records["records"])
        elif isinstance(real56_records, dict) and "summary" in real56_records:
            r56 = real56_records["summary"]
        elif isinstance(real56_records, list):
            r56 = summarize_real56(real56_records)
        else:
            r56 = {}
        if r56:
            m["real56_overall_wer"] = r56.get("overall_wer")
            m["real56_word_weighted_wer"] = r56.get("word_weighted_wer")
            bb = r56.get("by_bucket") or {}
            m["real56_cv_names_wer"] = bb.get("cv_names")
            m["real56_cv_indian_wer"] = bb.get("cv_indian")
            m["real56_ami_short_wer"] = bb.get("ami_short")
            m["real56_ami_spont_wer"] = bb.get("ami_spontaneous")

    if cleanup_payload is not None:
        summary = cleanup_payload.get("summary") or cleanup_payload
        by_b = summary.get("by_bucket") or {}
        restarts_b = by_b.get("restarts") or {}
        msp_b = by_b.get("multi_sentence_punct") or {}
        m["cleanup_overall_wer"] = summary.get("overall_clean_wer")
        m["overall_punct_f1"] = summary.get("overall_punct_f1")
        m["multi_sentence_punct_f1"] = msp_b.get("punct_f1")
        m["restarts_pass_rate"] = summary.get("self_correction_pass_rate")
        m["restarts_wer"] = restarts_b.get("clean_wer")
        m["name_recall"] = summary.get("name_recall")
        m["distractor_hallucinations"] = summary.get("distractor_hallucinations")
        m["no_chat_pass_rate"] = summary.get("no_chat_pass_rate")
        m["filler_strip_rate"] = summary.get("filler_strip_rate")
        m["meaning_preservation_rate"] = summary.get("meaning_preservation_rate")

    return m


def evaluate_gates(metrics: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluates all v3 ship gates on `metrics`. Returns (all_passed, per_gate_results)."""
    results: list[dict[str, Any]] = []
    all_passed = True
    for gate_name, key, op, threshold in GATES:
        val = metrics.get(key)
        if val is None:
            passed = False
        elif op == "<=":
            passed = float(val) <= threshold + 1e-12
        elif op == ">=":
            passed = float(val) >= threshold - 1e-12
        elif op == "==":
            passed = abs(float(val) - threshold) <= 1e-12
        else:
            raise ValueError(f"Unsupported gate operator: {op}")
        if not passed:
            all_passed = False
        results.append(
            {
                "gate": gate_name,
                "metric": key,
                "op": op,
                "threshold": threshold,
                "value": val,
                "passed": passed,
            }
        )
    return all_passed, results


def _fmt_val(key: str, val: Any) -> str:
    if val is None:
        return "N/A"
    if key == "distractor_hallucinations":
        return f"{int(round(float(val)))}"
    return f"{float(val) * 100:.2f}%"


def _fmt_thresh(key: str, op: str, threshold: float) -> str:
    if key == "distractor_hallucinations":
        return f"{op} {int(threshold)}"
    return f"{op} {threshold * 100:.1f}%"


def print_comparison_table(
    models: list[tuple[str, dict[str, Any]]],
    target_label: str | None = None,
) -> dict[str, tuple[bool, list[dict[str, Any]]]]:
    """Prints a side-by-side comparison table and per-gate PASS/FAIL breakdown."""
    verdicts: dict[str, tuple[bool, list[dict[str, Any]]]] = {}
    for label, metrics in models:
        verdicts[label] = evaluate_gates(metrics)

    col_w = 14
    header_cols = "".join(f"{label:>{col_w}s}" for label, _ in models)
    sep_len = 28 + 12 + col_w * len(models)

    print("\n" + "=" * sep_len)
    print("LFM3-AUDIO-2B v3 HARD SHIP-GATE COMPARISON")
    print("=" * sep_len)
    print(f"{'Gate / Metric':28s} {'Target':>12s}{header_cols}")
    print("-" * sep_len)

    for gate_name, key, op, threshold in GATES:
        t_str = _fmt_thresh(key, op, threshold)
        cells = []
        for label, metrics in models:
            val = metrics.get(key)
            _, gate_list = verdicts[label]
            g_ok = next(g["passed"] for g in gate_list if g["gate"] == gate_name)
            mark = "P" if g_ok else "F"
            cells.append(f"{_fmt_val(key, val)} [{mark}]")
        row_str = "".join(f"{c:>{col_w}s}" for c in cells)
        print(f"{gate_name:28s} {t_str:>12s}{row_str}")

    # Informational diagnostic rows (non-gating)
    print("-" * sep_len)
    for label_txt, key in (
        ("real56_word_weighted (info)", "real56_word_weighted_wer"),
        ("real56_ami_short_wer (info)", "real56_ami_short_wer"),
        ("real56_ami_spont_wer (info)", "real56_ami_spont_wer"),
        ("filler_strip_rate (info)", "filler_strip_rate"),
        ("meaning_pres_rate (info)", "meaning_preservation_rate"),
    ):
        row_str = "".join(f"{_fmt_val(key, m.get(key)):>{col_w}s}" for _, m in models)
        print(f"{label_txt:28s} {'info':>12s}{row_str}")

    print("-" * sep_len)
    summary_cells = []
    for label, _ in models:
        ok, g_list = verdicts[label]
        passed_n = sum(1 for g in g_list if g["passed"])
        verdict_txt = f"{'PASS' if ok else 'FAIL'} ({passed_n}/{len(g_list)})"
        summary_cells.append(verdict_txt)
    print(f"{'OVERALL SHIP GATE':28s} {'ALL PASS':>12s}" + "".join(f"{c:>{col_w}s}" for c in summary_cells))
    print("=" * sep_len)

    # Detailed gate failure summary per model (or focused on target_label)
    detail_labels = [target_label] if target_label and target_label in verdicts else [lbl for lbl, _ in models]
    for label in detail_labels:
        ok, g_list = verdicts[label]
        failed = [g for g in g_list if not g["passed"]]
        status = "PASS" if ok else "FAIL"
        print(f"\n[{label}] Ship Gate Verdict: {status} ({len(g_list) - len(failed)}/{len(g_list)} gates passed)")
        if failed:
            for g in failed:
                val_s = _fmt_val(g["metric"], g["value"])
                thr_s = _fmt_thresh(g["metric"], g["op"], g["threshold"])
                print(f"  FAIL  {g['gate']:26s}: {val_s:>8s} (required {thr_s})")
        else:
            print("  All v3 hard ship gates satisfied!")

    return verdicts


def run_live_evaluation(
    base_url: str,
    cleanup_manifest: Path,
    real56_manifest: Path,
    user_eval_manifest: Path | None,
    label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Runs 62-case cleanup + 56-clip real human + optional user eval against llama-server."""
    import httpx
    import eval_cleanup

    cleanup_cases = [
        json.loads(line)
        for line in cleanup_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    real56_items = json.loads(real56_manifest.read_text(encoding="utf-8"))
    user_cases = (
        [
            json.loads(line)
            for line in user_eval_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if user_eval_manifest and user_eval_manifest.exists()
        else []
    )

    cleanup_records: list[dict[str, Any]] = []
    real56_records: list[dict[str, Any]] = []
    user_records: list[dict[str, Any]] = []

    with httpx.Client(timeout=180.0) as client:
        print(f"\n[{label}] Evaluating {len(cleanup_cases)} cleanup cases ({cleanup_manifest})...", flush=True)
        for idx, case in enumerate(cleanup_cases, start=1):
            sys_prompt = prompts.full_system_prompt(
                case["style"],
                dictionary=case.get("dictionary") or (),
                screen_names=case.get("screen_names") or (),
            )
            dur_samples = int(float(case.get("dur", 5.0)) * 16_000)
            max_tok = prompts.max_tokens_for(dur_samples)
            raw, wall_ms, timings = eval_cleanup.query_audio(
                client, base_url, case["wav"], sys_prompt, max_tok
            )
            hyp = prompts.post_process(raw, case["style"])
            sc = eval_cleanup.score_case(case, hyp)
            cleanup_records.append(
                {
                    **case,
                    "system_prompt": sys_prompt,
                    "raw_hyp": raw,
                    "hyp": hyp,
                    "wall_ms": wall_ms,
                    "timings": timings,
                    "scores": sc,
                }
            )
            if idx % 15 == 0 or idx == len(cleanup_cases):
                print(
                    f"  [cleanup {idx:2d}/{len(cleanup_cases)}] {case['id']:30s} "
                    f"WER={sc['wer']:.2f} ({wall_ms:.0f}ms)",
                    flush=True,
                )

        print(f"\n[{label}] Evaluating {len(real56_items)} real human clips ({real56_manifest})...", flush=True)
        for idx, item in enumerate(real56_items, start=1):
            names = item.get("names") or ()
            sys_prompt = prompts.full_system_prompt("POLISHED", screen_names=names)
            dur_samples = int(float(item.get("dur", 5.0)) * 16_000)
            max_tok = prompts.max_tokens_for(dur_samples)
            raw, wall_ms, _ = eval_cleanup.query_audio(
                client, base_url, item["wav"], sys_prompt, max_tok
            )
            hyp = prompts.post_process(raw, "POLISHED")
            w = eval_cleanup.compute_wer(item["ref"], hyp)
            real56_records.append(
                {
                    "id": item["id"],
                    "bucket": item["bucket"],
                    "ref": item["ref"],
                    "raw_hyp": raw,
                    "hyp": hyp,
                    "wer": w,
                    "wall_ms": wall_ms,
                    "names": list(names),
                }
            )
            if idx % 14 == 0 or idx == len(real56_items):
                print(
                    f"  [real56 {idx:2d}/{len(real56_items)}] {item['id']:22s} "
                    f"WER={w:.2f} ({wall_ms:.0f}ms)",
                    flush=True,
                )

        if user_cases:
            print(f"\n[{label}] Evaluating {len(user_cases)} held-out user recordings...", flush=True)
            for idx, case in enumerate(user_cases, start=1):
                style = case.get("style") or "POLISHED"
                sys_prompt = prompts.full_system_prompt(
                    style,
                    dictionary=case.get("dictionary") or (),
                    screen_names=case.get("screen_names") or case.get("names") or (),
                )
                dur_samples = int(float(case.get("dur", 5.0)) * 16_000)
                max_tok = prompts.max_tokens_for(dur_samples)
                raw, wall_ms, _ = eval_cleanup.query_audio(
                    client, base_url, case["wav"], sys_prompt, max_tok
                )
                hyp = prompts.post_process(raw, style)
                target = case.get("target") or case.get("ref") or ""
                w = eval_cleanup.compute_wer(target, hyp)
                pf1 = eval_cleanup.compute_punct_f1(target, hyp)
                user_records.append(
                    {
                        **case,
                        "raw_hyp": raw,
                        "hyp": hyp,
                        "wer": round(w, 4),
                        "punct_f1": round(pf1, 4),
                        "wall_ms": wall_ms,
                    }
                )

    cleanup_summary = eval_cleanup.summarize(cleanup_records)
    cleanup_payload = {
        "label": label,
        "summary": cleanup_summary,
        "cases": cleanup_records,
    }
    user_payload: dict[str, Any] | None = None
    if user_records:
        user_payload = score_user_eval_records(user_records)
        print(
            f"\n[{label}] User Eval (n={user_payload['n']}): "
            f"WER={user_payload['mean_wer']*100:.2f}% | "
            f"WW-WER={user_payload['word_weighted_wer']*100:.2f}% | "
            f"Punct F1={user_payload['mean_punct_f1']*100:.1f}% | "
            f"ZeroPunct(>15w)={user_payload['long_clip_zero_punct_count']}/{user_payload['n']} | "
            f"FillerLeak={user_payload['filler_leak_count']}/{user_payload['n']} | "
            f"mean_ms={user_payload.get('mean_wall_ms', 0.0):.0f}"
        )

    return cleanup_payload, real56_records, user_payload


def _load_json_if_exists(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    default_ngl = 99 if sys.platform == "darwin" else 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare-only", action="store_true", help="Compare precomputed JSONs without running inference")
    ap.add_argument("--label", default="candidate", help="Label for candidate model in comparison table")
    ap.add_argument("--gate-target", default=None, help="Which model label controls exit code (default: candidate, or latest in compare-only)")

    # Live inference options
    ap.add_argument("--model", default=None, help="Path to candidate LFM3-Audio-2B GGUF")
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ, help="Path to mmproj GGUF")
    ap.add_argument("--llama-server", default=DEFAULT_LLAMA_SERVER, help="Path to llama-server binary")
    ap.add_argument("--url", default=None, help="Existing llama-server URL (skip launching)")
    ap.add_argument("--port", type=int, default=18924)
    ap.add_argument("--ngl", type=int, default=default_ngl, help="GPU layers (99 for Mac Metal, 0 for CPU)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cleanup-manifest", type=Path, default=DEFAULT_CLEANUP_MANIFEST)
    ap.add_argument("--real56-manifest", type=Path, default=DEFAULT_REAL56_MANIFEST)
    ap.add_argument("--user-eval-manifest", type=Path, default=None, help="Optional held-out user_eval_manifest.jsonl")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write JSON results & gate report")

    # Precomputed baseline / compare-only paths
    ap.add_argument("--base-62", type=Path, default=DEFAULT_BASE_62)
    ap.add_argument("--v1-62", type=Path, default=DEFAULT_V1_62)
    ap.add_argument("--v2-62", type=Path, default=DEFAULT_V2_62)
    ap.add_argument("--real56-baselines", type=Path, default=DEFAULT_REAL56_BASELINES)
    ap.add_argument("--candidate-62", type=Path, default=None, help="Precomputed 62-case JSON for candidate (--compare-only)")
    ap.add_argument("--candidate-real56", type=Path, default=None, help="Precomputed real56 JSON for candidate (--compare-only)")
    ap.add_argument("--compare-user-json", type=Path, default=None, help="Precomputed multi-model user comparison JSON (e.g. kush40_comparison.json) for --compare-only")
    args = ap.parse_args()

    # Load baseline reference models (base, v1, v2) if available
    real56_base_data = _load_json_if_exists(args.real56_baselines) or {}
    models_to_compare: list[tuple[str, dict[str, Any]]] = []

    base_62 = _load_json_if_exists(args.base_62)
    if base_62 is not None or "base_clean" in real56_base_data:
        models_to_compare.append(("base", extract_metrics(base_62, real56_base_data.get("base_clean"))))

    v1_62 = _load_json_if_exists(args.v1_62)
    if v1_62 is not None or "v1_clean" in real56_base_data:
        models_to_compare.append(("v1", extract_metrics(v1_62, real56_base_data.get("v1_clean"))))

    v2_62 = _load_json_if_exists(args.v2_62)
    if v2_62 is not None or "v2_clean" in real56_base_data:
        models_to_compare.append(("v2", extract_metrics(v2_62, real56_base_data.get("v2_clean"))))

    user_payload: dict[str, Any] | None = None
    target_label = args.gate_target

    if args.compare_only:
        cand_62 = _load_json_if_exists(args.candidate_62)
        cand_r56 = _load_json_if_exists(args.candidate_real56)
        if cand_62 is not None or cand_r56 is not None:
            models_to_compare.append((args.label, extract_metrics(cand_62, cand_r56)))
            if target_label is None:
                target_label = args.label
        elif not models_to_compare:
            print("ERROR: No precomputed result JSONs found to compare.", file=sys.stderr)
            return 1
        elif target_label is None:
            target_label = models_to_compare[-1][0]
    else:
        if not args.url and not args.model:
            ap.error("Provide --model PATH (or --url URL) for live evaluation, or pass --compare-only.")
        import eval_cleanup

        proc: subprocess.Popen | None = None
        base_url = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{args.port}"
        log_path = Path(f"/tmp/lfm3_v3_gate_srv_{args.port}.log")
        if not args.url:
            print(
                f"Starting llama-server (ngl={args.ngl}, threads={args.threads}) for {args.model}...",
                flush=True,
            )
            proc = eval_cleanup.start_server(
                llama_server=args.llama_server,
                model=args.model,
                mmproj=args.mmproj,
                port=args.port,
                ngl=args.ngl,
                threads=args.threads,
                log_path=log_path,
            )
        try:
            cand_62, cand_r56, user_payload = run_live_evaluation(
                base_url=base_url,
                cleanup_manifest=args.cleanup_manifest,
                real56_manifest=args.real56_manifest,
                user_eval_manifest=args.user_eval_manifest,
                label=args.label,
            )
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

        models_to_compare.append((args.label, extract_metrics(cand_62, cand_r56)))
        if target_label is None:
            target_label = args.label

        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / f"{args.label}_cleanup_62.json").write_text(
                json.dumps(cand_62, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (args.out_dir / f"{args.label}_real56.json").write_text(
                json.dumps({"label": args.label, "summary": summarize_real56(cand_r56), "records": cand_r56}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if user_payload is not None:
                (args.out_dir / f"{args.label}_user_eval.json").write_text(
                    json.dumps(user_payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )

    verdicts = print_comparison_table(
        models_to_compare,
        target_label=None if (args.compare_only and args.gate_target is None and args.candidate_62 is None) else target_label,
    )

    user_comparison_results: dict[str, dict[str, Any]] | None = None
    if args.compare_only and args.compare_user_json is not None:
        if args.user_eval_manifest is None or not args.user_eval_manifest.exists():
            print("ERROR: --compare-user-json requires an existing --user-eval-manifest.", file=sys.stderr)
            return 1
        if not args.compare_user_json.exists():
            print(f"ERROR: --compare-user-json not found: {args.compare_user_json}", file=sys.stderr)
            return 1
        user_comparison_results = compare_user_eval_json(
            comparison_json=args.compare_user_json,
            gold_manifest=args.user_eval_manifest,
        )
        print_user_eval_comparison_table(
            user_comparison_results,
            manifest_label=args.user_eval_manifest.name,
        )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "target_label": target_label,
            "target_passed": bool(verdicts[target_label][0]) if target_label in verdicts else False,
            "models": {
                lbl: {
                    "passed": ok,
                    "metrics": dict(m),
                    "gates": g_list,
                }
                for (lbl, m) in models_to_compare
                for ok, g_list in [verdicts[lbl]]
            },
            "user_eval": user_payload if user_payload is not None else user_comparison_results,
        }
        (args.out_dir / "v3_gate_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if target_label not in verdicts:
        print(f"ERROR: --gate-target {target_label!r} not in evaluated models: {list(verdicts.keys())}", file=sys.stderr)
        return 1

    return 0 if verdicts[target_label][0] else 1


if __name__ == "__main__":
    sys.exit(main())
