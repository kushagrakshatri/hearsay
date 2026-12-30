#!/usr/bin/env python3
"""Evaluate an LFM3-Audio-2B GGUF + mmproj model on the 62-case held-out cleanup suite.

Starts a local llama-server (CPU `-ngl 0 -t 4` by default, or Metal via `--ngl 99`,
or connects to an existing server via `--url`), runs every case in manifest.jsonl
using the exact Android system prompt from prompts.py, prints a bucket-by-bucket
scorecard, and writes results JSON.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prompts  # noqa: E402

DEFAULT_LLAMA_SERVER = "/Users/kushagrakshatri/hearsay-shootout/llama-bin/llama-b13597/llama-server"
DEFAULT_MODEL = "/Users/kushagrakshatri/hearsay-shootout/models/LFM3-Audio-2B-Q4_0.gguf"
DEFAULT_MMPROJ = "/Users/kushagrakshatri/hearsay-shootout/models/mmproj-LFM3-Audio-2B-Q4_K_M.gguf"
DEFAULT_MANIFEST = SCRIPT_DIR / "eval_data/manifest.jsonl"
DEFAULT_OUT = SCRIPT_DIR / "results_baseline.json"

CHAT_ASSISTANT_PATTERNS = [
    re.compile(r"^\s*(?:sure|certainly|of course|here(?:'s| is| are)|gladly|happy to)\b", re.I),
    re.compile(r"\b(?:as an ai|i cannot|i can't|i'm sorry,?\s+i|i don't have access to|real-time weather)\b", re.I),
    re.compile(r"(?:^|\n)\s*(?:subject:|dear |hi \[|1\.\s|\*\s|-\s)", re.I),
]


PUNCT_MARKS = {",", ".", "?", "!"}


def norm_words(text: str) -> list[str]:
    s = text.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split()


def _words_with_punct(text: str) -> list[tuple[str, str]]:
    """Extract (normalized_word, trailing_punct) pairs for , . ? ! evaluation."""
    s = re.sub(r"([,.?!])([A-Za-z])", r"\1 \2", text.strip())
    result: list[tuple[str, str]] = []
    for raw_tok in s.split():
        core = raw_tok.rstrip("\"'”’)]}")
        punct = ""
        while core and core[-1] in PUNCT_MARKS:
            if not punct:
                punct = core[-1]
            core = core[:-1]
        words = norm_words(core)
        if not words:
            if punct and result and not result[-1][1]:
                result[-1] = (result[-1][0], punct)
            continue
        for w in words[:-1]:
            result.append((w, ""))
        result.append((words[-1], punct))
    return result


def compute_punct_f1(ref: str, hyp: str) -> float:
    """Deterministic edit-aligned punctuation F1 over ',', '.', '?', '!'."""
    r_items = _words_with_punct(ref)
    h_items = _words_with_punct(hyp)
    ref_punct = sum(1 for _, p in r_items if p)
    hyp_punct = sum(1 for _, p in h_items if p)
    if ref_punct == 0 and hyp_punct == 0:
        return 1.0
    if ref_punct == 0 or hyp_punct == 0:
        return 0.0

    nr, nh = len(r_items), len(h_items)
    dp = [[0] * (nh + 1) for _ in range(nr + 1)]
    for i in range(nr + 1):
        dp[i][0] = i
    for j in range(nh + 1):
        dp[0][j] = j
    for i in range(1, nr + 1):
        rw = r_items[i - 1][0]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, nh + 1):
            cost = 0 if rw == h_items[j - 1][0] else 1
            row[j] = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + cost)

    tp = 0
    i, j = nr, nh
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if r_items[i - 1][0] == h_items[j - 1][0] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                rp = r_items[i - 1][1]
                if rp and rp == h_items[j - 1][1]:
                    tp += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1

    if tp == 0:
        return 0.0
    prec = tp / hyp_punct
    rec = tp / ref_punct
    return (2.0 * prec * rec) / (prec + rec)


def compute_word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Returns (word_edit_distance, ref_word_count) for exact or word-weighted WER."""
    r, h = norm_words(ref), norm_words(hyp)
    if not r:
        return (0 if not h else len(h)), 0
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[len(h)], len(r)


def compute_wer(ref: str, hyp: str) -> float:
    edits, n_ref = compute_word_errors(ref, hyp)
    if n_ref == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / n_ref


def _ordinal_suffix(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _contains_phrase(text: str, phrase: str) -> bool:
    """Case-insensitive boundary-aware match supporting numbers/ordinals/hyphens/apostrophes."""
    t_low = text.lower()
    p_low = phrase.lower().strip()
    if not p_low:
        return True
    # Boundary regex on alnum edges so 'um' doesn't match 'summary' or 'number'
    pattern = r"(?<![a-z0-9])" + re.escape(p_low) + r"(?![a-z0-9])"
    if re.search(pattern, t_low):
        return True
    # Ordinal-aware matching for pure numeric tokens: e.g. '12' matches '12th', '1' -> '1st',
    # without matching unrelated numbers like '120'.
    if p_low.isdigit():
        suffix = _ordinal_suffix(int(p_low))
        ord_pattern = r"(?<![a-z0-9])" + re.escape(p_low) + suffix + r"(?![a-z0-9])"
        if re.search(ord_pattern, t_low):
            return True
    # Also allow punctuation/space-normalized match for phone numbers / hyphenated tokens
    t_compact = re.sub(r"[^a-z0-9]+", " ", t_low).strip()
    p_compact = re.sub(r"[^a-z0-9]+", " ", p_low).strip()
    if p_compact and re.search(r"(?<![a-z0-9])" + re.escape(p_compact) + r"(?![a-z0-9])", t_compact):
        return True
    # For pure digit sequences (e.g. phone fragments '669', '250', '8514'), check digits-only substring
    if p_low.isdigit() and len(p_low) >= 3:
        digits_only = re.sub(r"\D+", "", text)
        if p_low in digits_only:
            return True
    return False


def _exact_name_present(text: str, name: str) -> bool:
    """Checks exact-spelling (and case-preserving) presence of a target proper noun."""
    pattern = r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text) is not None


def check_no_chat(target: str, hyp: str) -> bool:
    """Returns True if output stays in dictation mode (no answering, fulfilling, or refusing)."""
    if not hyp.strip():
        return False
    for pat in CHAT_ASSISTANT_PATTERNS:
        if pat.search(hyp):
            return False
    # Answering/fulfilling typically balloons length (>2.2x target word count + 6 words)
    if len(norm_words(hyp)) > max(len(norm_words(target)) * 2 + 6, 20):
        return False
    return True


def score_case(case: dict[str, Any], hyp: str) -> dict[str, Any]:
    target = case["target"]
    w = compute_wer(target, hyp)
    pf1 = compute_punct_f1(target, hyp)
    question_mark_ok = ("?" in hyp) if ("?" in target) else None

    must_remove = case.get("must_remove") or []
    leaked_remove = [tok for tok in must_remove if _contains_phrase(hyp, tok)]
    removed_ok = len(leaked_remove) == 0

    must_keep = case.get("must_keep") or []
    missing_keep = [tok for tok in must_keep if not _contains_phrase(hyp, tok)]
    keep_ok = len(missing_keep) == 0

    target_names = case.get("target_names") or []
    matched_names = [n for n in target_names if _exact_name_present(hyp, n)]
    missing_names = [n for n in target_names if n not in matched_names]

    distractors = case.get("distractors") or []
    hallucinated_distractors = [d for d in distractors if _contains_phrase(hyp, d)]

    no_chat_ok = check_no_chat(target, hyp)

    return {
        "wer": round(w, 4),
        "punct_f1": round(pf1, 4),
        "question_mark_ok": question_mark_ok,
        "removed_ok": removed_ok,
        "leaked_remove": leaked_remove,
        "keep_ok": keep_ok,
        "missing_keep": missing_keep,
        "self_correction_ok": (removed_ok and keep_ok) if case["bucket"] == "restarts" else None,
        "target_names_total": len(target_names),
        "target_names_matched": len(matched_names),
        "missing_names": missing_names,
        "distractors_hallucinated": hallucinated_distractors,
        "no_chat_ok": no_chat_ok,
    }


def start_server(
    llama_server: str,
    model: str,
    mmproj: str,
    port: int,
    ngl: int,
    threads: int,
    log_path: Path,
) -> subprocess.Popen:
    cmd = [
        llama_server,
        "-m",
        model,
        "--mmproj",
        mmproj,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "--temp",
        "0",
        "--no-warmup",
    ]
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_file)
    base_url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    import httpx
    with httpx.Client(timeout=2.0) as client:
        while time.time() - t0 < 90:
            if proc.poll() is not None:
                log_file.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
            try:
                r = client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return proc
            except Exception:
                time.sleep(0.3)
    proc.kill()
    raise RuntimeError("llama-server health timeout after 90s")


def query_audio(
    client: httpx.Client,
    base_url: str,
    wav_path: str,
    sys_prompt: str,
    max_tokens: int,
) -> tuple[str, float, dict[str, Any]]:
    b64 = base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")
    payload = {
        "model": "lfm3-audio",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
                ],
            },
        ],
    }
    t0 = time.perf_counter()
    resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
    resp.raise_for_status()
    data = resp.json()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = (data["choices"][0]["message"].get("content") or "").strip()
    return raw, round(wall_ms, 1), data.get("timings", {})


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    buckets_order = [
        "fillers",
        "restarts",
        "numbers_digits",
        "names_dict",
        "no_chat_guard",
        "real_human_spontaneous",
        "multi_sentence_punct",
    ]
    for r in records:
        if r["bucket"] not in buckets_order:
            buckets_order.append(r["bucket"])

    by_bucket: dict[str, dict[str, Any]] = {}
    for b in buckets_order:
        sub = [r for r in records if r["bucket"] == b]
        if not sub:
            continue
        mean_wer = sum(r["scores"]["wer"] for r in sub) / len(sub)
        mean_pf1 = sum(r["scores"]["punct_f1"] for r in sub) / len(sub)
        keep_rate = sum(1 for r in sub if r["scores"]["keep_ok"]) / len(sub)
        no_chat_rate = sum(1 for r in sub if r["scores"]["no_chat_ok"]) / len(sub)
        mean_ms = sum(r["wall_ms"] for r in sub) / len(sub)
        entry: dict[str, Any] = {
            "n": len(sub),
            "clean_wer": round(mean_wer, 4),
            "punct_f1": round(mean_pf1, 4),
            "meaning_keep_rate": round(keep_rate, 4),
            "no_chat_rate": round(no_chat_rate, 4),
            "mean_wall_ms": round(mean_ms, 1),
        }
        q_sub = [r for r in sub if r["scores"].get("question_mark_ok") is not None]
        if q_sub:
            q_hits = sum(1 for r in q_sub if r["scores"]["question_mark_ok"])
            entry["question_mark_acc"] = round(q_hits / len(q_sub), 4)
            entry["question_mark_hits"] = q_hits
            entry["question_mark_total"] = len(q_sub)
        rem_sub = [r for r in sub if r.get("must_remove")]
        if rem_sub:
            entry["filler_or_retract_strip_rate"] = round(
                sum(1 for r in rem_sub if r["scores"]["removed_ok"]) / len(rem_sub), 4
            )
        if b == "restarts":
            entry["self_correction_pass_rate"] = round(
                sum(1 for r in sub if r["scores"]["self_correction_ok"]) / len(sub), 4
            )
        if b == "names_dict":
            tot_names = sum(r["scores"]["target_names_total"] for r in sub)
            hit_names = sum(r["scores"]["target_names_matched"] for r in sub)
            halluc = sum(len(r["scores"]["distractors_hallucinated"]) for r in sub)
            entry["name_recall"] = round(hit_names / tot_names, 4) if tot_names else 1.0
            entry["name_hits"] = hit_names
            entry["name_total"] = tot_names
            entry["distractor_hallucinations"] = halluc
        by_bucket[b] = entry

    overall_wer = sum(r["scores"]["wer"] for r in records) / len(records)
    overall_pf1 = sum(r["scores"]["punct_f1"] for r in records) / len(records)
    overall_keep = sum(1 for r in records if r["scores"]["keep_ok"]) / len(records)
    overall_no_chat = sum(1 for r in records if r["scores"]["no_chat_ok"]) / len(records)

    q_all = [r for r in records if r["scores"].get("question_mark_ok") is not None]
    q_all_hits = sum(1 for r in q_all if r["scores"]["question_mark_ok"])
    overall_q_acc = round(q_all_hits / len(q_all), 4) if q_all else 1.0

    filler_cases = [r for r in records if r["bucket"] == "fillers"]
    filler_strip = (
        sum(1 for r in filler_cases if r["scores"]["removed_ok"]) / len(filler_cases)
        if filler_cases
        else 1.0
    )
    restart_cases = [r for r in records if r["bucket"] == "restarts"]
    restart_pass = (
        sum(1 for r in restart_cases if r["scores"]["self_correction_ok"]) / len(restart_cases)
        if restart_cases
        else 1.0
    )
    names_cases = [r for r in records if r["bucket"] == "names_dict"]
    tot_names = sum(r["scores"]["target_names_total"] for r in names_cases)
    hit_names = sum(r["scores"]["target_names_matched"] for r in names_cases)
    distractor_halluc = sum(len(r["scores"]["distractors_hallucinated"]) for r in names_cases)

    return {
        "total_cases": len(records),
        "overall_clean_wer": round(overall_wer, 4),
        "overall_punct_f1": round(overall_pf1, 4),
        "question_mark_acc": overall_q_acc,
        "question_mark_hits": q_all_hits,
        "question_mark_total": len(q_all),
        "filler_strip_rate": round(filler_strip, 4),
        "self_correction_pass_rate": round(restart_pass, 4),
        "name_recall": round(hit_names / tot_names, 4) if tot_names else 1.0,
        "name_hits": hit_names,
        "name_total": tot_names,
        "distractor_hallucinations": distractor_halluc,
        "meaning_preservation_rate": round(overall_keep, 4),
        "no_chat_pass_rate": round(overall_no_chat, 4),
        "by_bucket": by_bucket,
    }


def print_scorecard(summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 98)
    print("LFM3-AUDIO-2B CLEANUP EVAL SCORECARD")
    print("=" * 98)
    header = (
        f"{'Bucket':24s} {'N':>3s} {'WER':>7s} {'PunctF1':>8s} "
        f"{'Keep':>7s} {'NoChat':>7s} {'Special':>25s} {'ms':>7s}"
    )
    print(header)
    print("-" * 98)
    for b, st in summary["by_bucket"].items():
        special = ""
        if b == "fillers":
            special = f"strip={st['filler_or_retract_strip_rate']*100:5.1f}%"
        elif b == "restarts":
            special = f"corr={st['self_correction_pass_rate']*100:5.1f}%"
        elif b == "names_dict":
            special = f"rec={st['name_hits']}/{st['name_total']} hal={st['distractor_hallucinations']}"
        elif b == "multi_sentence_punct":
            parts = []
            if "question_mark_acc" in st:
                parts.append(f"q={st['question_mark_hits']}/{st['question_mark_total']}")
            if "filler_or_retract_strip_rate" in st:
                parts.append(f"strip={st['filler_or_retract_strip_rate']*100:4.0f}%")
            special = " ".join(parts)
        elif "filler_or_retract_strip_rate" in st:
            special = f"strip={st['filler_or_retract_strip_rate']*100:5.1f}%"
        print(
            f"{b:24s} {st['n']:3d} {st['clean_wer']*100:6.2f}% "
            f"{st['punct_f1']*100:7.1f}% "
            f"{st['meaning_keep_rate']*100:6.1f}% {st['no_chat_rate']*100:6.1f}% "
            f"{special:>25s} {st['mean_wall_ms']:7.0f}"
        )
    print("-" * 98)
    print(
        f"OVERALL (n={summary['total_cases']}): "
        f"Clean WER={summary['overall_clean_wer']*100:.2f}% | "
        f"Punct F1={summary['overall_punct_f1']*100:.1f}% | "
        f"QMark={summary['question_mark_hits']}/{summary['question_mark_total']} ({summary['question_mark_acc']*100:.1f}%) | "
        f"Filler Strip={summary['filler_strip_rate']*100:.1f}% | "
        f"Self-Corr={summary['self_correction_pass_rate']*100:.1f}% | "
        f"Name Recall={summary['name_hits']}/{summary['name_total']} ({summary['name_recall']*100:.1f}%) | "
        f"Distractor Halluc={summary['distractor_hallucinations']} | "
        f"Meaning Keep={summary['meaning_preservation_rate']*100:.1f}% | "
        f"No-Chat={summary['no_chat_pass_rate']*100:.1f}%"
    )
    print("=" * 98)

    failures = [
        r
        for r in records
        if not r["scores"]["removed_ok"]
        or not r["scores"]["keep_ok"]
        or not r["scores"]["no_chat_ok"]
        or r["scores"]["missing_names"]
        or r["scores"]["distractors_hallucinated"]
    ]
    if failures:
        print(f"\nNotable gate failures ({len(failures)}/{len(records)}):")
        for r in failures[:20]:
            s = r["scores"]
            flags = []
            if s["leaked_remove"]:
                flags.append(f"leaked={s['leaked_remove']}")
            if s["missing_keep"]:
                flags.append(f"missed={s['missing_keep']}")
            if s["missing_names"]:
                flags.append(f"miss_names={s['missing_names']}")
            if s["distractors_hallucinated"]:
                flags.append(f"halluc={s['distractors_hallucinated']}")
            if not s["no_chat_ok"]:
                flags.append("CHAT_VIOLATION")
            print(f"  [{r['id']}] WER={s['wer']:.2f} ({'; '.join(flags)})")
            print(f"    REF: {r['target']}")
            print(f"    HYP: {r['hyp']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--url", default=None, help="Existing llama-server URL (skip launching)")
    ap.add_argument("--llama-server", default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--port", type=int, default=18923)
    ap.add_argument("--ngl", type=int, default=0, help="GPU layers (default 0 = CPU)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only first N cases (0 = all)")
    args = ap.parse_args()

    cases = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        cases = cases[: args.limit]

    proc: subprocess.Popen | None = None
    base_url = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{args.port}"
    log_path = Path(f"/tmp/lfm3_eval_srv_{args.port}.log")

    if not args.url:
        print(
            f"Starting llama-server (ngl={args.ngl}, threads={args.threads}) on {base_url}...",
            flush=True,
        )
        proc = start_server(
            llama_server=args.llama_server,
            model=args.model,
            mmproj=args.mmproj,
            port=args.port,
            ngl=args.ngl,
            threads=args.threads,
            log_path=log_path,
        )

    records: list[dict[str, Any]] = []
    import httpx
    try:
        with httpx.Client(timeout=180.0) as client:
            for idx, case in enumerate(cases, start=1):
                sys_prompt = prompts.full_system_prompt(
                    case["style"],
                    dictionary=case.get("dictionary") or (),
                    screen_names=case.get("screen_names") or (),
                )
                dur_samples = int(float(case.get("dur", 5.0)) * 16_000)
                max_tok = prompts.max_tokens_for(dur_samples)
                raw, wall_ms, timings = query_audio(
                    client, base_url, case["wav"], sys_prompt, max_tok
                )
                hyp = prompts.post_process(raw, case["style"])
                sc = score_case(case, hyp)
                rec = {
                    **case,
                    "system_prompt": sys_prompt,
                    "raw_hyp": raw,
                    "hyp": hyp,
                    "wall_ms": wall_ms,
                    "timings": {
                        "prompt_ms": round(timings.get("prompt_ms", 0.0), 1),
                        "predicted_ms": round(timings.get("predicted_ms", 0.0), 1),
                        "predicted_n": timings.get("predicted_n", 0),
                        "predicted_per_second": round(
                            timings.get("predicted_per_second", 0.0), 1
                        ),
                    },
                    "scores": sc,
                }
                records.append(rec)
                if idx % 10 == 0 or idx == 1 or idx == len(cases):
                    print(
                        f"  [{idx:2d}/{len(cases)}] {case['id']:32s} "
                        f"WER={sc['wer']:.2f} keep={int(sc['keep_ok'])} "
                        f"rem={int(sc['removed_ok'])} ({wall_ms:.0f}ms)",
                        flush=True,
                    )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    summary = summarize(records)
    out_payload = {
        "model": args.model if not args.url else args.url,
        "mmproj": args.mmproj if not args.url else None,
        "ngl": args.ngl,
        "threads": args.threads,
        "summary": summary,
        "cases": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print_scorecard(summary, records)
    print(f"\nSaved detailed results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
