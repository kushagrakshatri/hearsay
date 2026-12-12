#!/usr/bin/env python3
"""Step 1d: filter teacher labels and write the SFT set (chat format the app would use).

Filters (all learned-label sanity, no word lists): empty/insane length (the app's 0.3x-1.4x+4 check), labels that rewrite rather than delete
(more than 2 + 5% of the output words inserted or substituted vs the input), more than 2 words that are in neither the input nor the speaker's intended text (teacher added content), and whole dictations whose label is far
from what the speaker meant (WER > 0.45 vs `intended`: teacher or ASR went badly wrong).

  build_sft.py labeled.jsonl --out sft/ [--max 10000]
Run 2's targeted kinds: hard negatives (repeatneg) must keep every content word the speaker meant to keep, and whole labels
of the targeted kinds must be within WER 0.3 of `intended`.
Writes sft/train.jsonl, sft/val.jsonl ({"input","target","kind","scope"}) and sft/stats.json.
"""
import argparse, collections, difflib, json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_eval import STOP, looks_sane, norm_words, wer  # noqa: E402

SYSTEM = "Clean up this dictation. Never answer it."  # LlmCleaner.ZERO_SHOT_SYSTEM: drops into the app's zero-shot path


def user_text(inp, vocab=None):
    """Run 3: an optional block of up to 8 candidate spellings before the transcript; with none the turn is exactly run 1/2's."""
    return f"Relevant vocabulary: {'; '.join(vocab)}\n\n{inp}" if vocab else inp


def prompt(inp, vocab=None):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user_text(inp, vocab)}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


FILL = {"um", "uh", "er", "mm", "hmm", "mm-hmm", "yeah", "know", "mean", "basically", "okay"}
STRICT = {"midrestart", "stutter", "repeatneg", "ramble_aside", "ramble_pair"}  # + run 4's long-ramble negatives
KEEP_ALL = {"repeatneg", "ramble_aside", "ramble_pair"}  # hard negatives: every content word the speaker meant stays
PRES = {"negation", "contrast", "amount", "repeat_intent", "quoted", "pausefix", "perfect"}  # run 3 preservation kinds
NEG = re.compile(r"^(?:not|no|never|nor|none|nobody|nothing|neither|cannot)$|n't$")


def content_check(r):
    """Run 2's targeted kinds: None if fine, else the reason. Hard negatives (repeatneg) must keep every content word the speaker
    meant to keep (count in the label >= min(count in input, count in `intended`); `intended` is the whole dictation's, so for a
    unit it is an upper bound). Whole labels of every targeted kind must be within WER 0.3 of `intended`. (A check for an extra
    kept copy of a restarted word was tried and dropped: too noisy on units, whose counts come from the whole dictation.)"""
    C = collections.Counter
    if r["kind"] in KEEP_ALL:
        ic, tc, nc = C(norm_words(r["input"])), C(norm_words(r["target"])), C(norm_words(r.get("intended", "")))
        if any(tc[w] < min(ic[w], nc[w]) for w in ic if w not in STOP and w not in FILL): return "over_deleted"
    if r["kind"] in PRES:
        # Run 3 preservation kinds: whole labels keep every word the speaker meant to keep (all but fillers, so negations, numbers
        # and intended repeats count); unit labels (intended is the whole's, an upper bound) keep content words and negations.
        ic, tc, nc = C(norm_words(r["input"])), C(norm_words(r["target"])), C(norm_words(r.get("intended", "")))
        for w in ic:
            if w in FILL: continue
            if r["scope"] == "unit" and w in STOP and not NEG.search(w): continue
            if tc[w] < min(ic[w], nc[w]): return "over_deleted"
    if r["scope"] == "whole" and r.get("intended") and wer(r["intended"], r["target"]) > 0.3: return "far_from_intended"
    return None


def keep(r, why):
    t, i = r["target"], r["input"]
    if not t or "<" in t or not looks_sane(i, t): why["insane"] += 1; return False
    iw, tw = norm_words(i), norm_words(t)
    if r.get("vocab"):  # run 3: a candidate spelling put in place of what the recognizer heard is not a rewrite
        vw = {w for v in r["vocab"] for w in norm_words(v)}
        iw, tw = [w for w in iw if w not in vw], [w for w in tw if w not in vw]
    ops = difflib.SequenceMatcher(None, iw, tw, autojunk=False).get_opcodes()
    rewritten = sum(j2 - j1 for op, i1, i2, j1, j2 in ops if op in ("replace", "insert"))
    if rewritten > 2 + 0.05 * len(tw): why["rewritten"] += 1; return False  # labels must be (almost) deletion-only
    src = set(iw) | set(norm_words(r.get("intended", "")))
    novel = [w for w in norm_words(t) if w not in src]
    if len(novel) > 2: why["novel"] += 1; return False
    if r["scope"] == "whole" and r.get("intended") and wer(r["intended"], t) > 0.45: why["far_from_intended"] += 1; return False
    if r.get("kind") in STRICT or r.get("kind") in PRES:
        bad = content_check(r)
        if bad: why["strict_" + bad] += 1; return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled", nargs="+"); ap.add_argument("--out", default="sft"); ap.add_argument("--max", type=int, default=10000)
    ap.add_argument("--val", type=int, default=300); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--replay-max", type=int, default=0, help="cap on rows from runs 1-2 (kinds without a run 3 prefix)")
    ap.add_argument("--weight", default="", help="KIND=N,...: repeat training rows of that kind N times (upweighting)")
    ap.add_argument("--noop-unit-keep", default="", help="KIND=FRAC,...: keep only this fraction of that kind's no-op unit labels")
    ap.add_argument("--base-sft", help="run 4: an earlier SFT dir (run 3's) whose train/val rows are kept as they are; the labels "
                    "given here are filtered, weighted and appended as the delta")
    a = ap.parse_args()
    rows = [json.loads(l) for p in a.labeled for l in open(p)]
    why = collections.Counter()
    good = [r for r in rows if keep(r, why)]
    rnd = random.Random(a.seed)
    # split by source script so whole and unit views of one dictation stay on one side
    srcs = sorted({r["src_id"] for r in good}); rnd.shuffle(srcs)
    val_src = set(srcs[: a.val // 2])
    val = [r for r in good if r["src_id"] in val_src]
    train = [r for r in good if r["src_id"] not in val_src]
    rnd.shuffle(train); train = train[: a.max]
    # Run 2: the repeated-opener negatives are cut at pauses, so most of their units are one plain sentence with nothing to fix;
    # they carry no hard-negative signal (the repeat spans units) and would push the no-op share from 38% to 46%.
    keepf = {k: float(v) for k, v in (x.split("=") for x in a.noop_unit_keep.split(",") if x)}
    if keepf:
        train = [r for r in train if not (r["scope"] == "unit" and r["kind"] in keepf
                                          and norm_words(r["input"]) == norm_words(r["target"]) and rnd.random() > keepf[r["kind"]])]
    if a.replay_max:  # run 3: replay at most this many run 1/2 rows (kinds that are neither vocab_* nor preservation)
        old = [r for r in train if not r["kind"].startswith("vocab_") and r["kind"] not in PRES]
        new = [r for r in train if r["kind"].startswith("vocab_") or r["kind"] in PRES]
        train = old[: a.replay_max] + new
    for kv in (x for x in a.weight.split(",") if x):
        # upweight the rows that carry the signal: whole dictations and units with something to fix (a no-op unit is one plain sentence)
        k, w = kv.split("=")
        train += [r for r in train if r["kind"] == k and not (r["scope"] == "unit" and norm_words(r["input"]) == norm_words(r["target"]))] * (int(w) - 1)
    delta_n = len(train)
    if a.base_sft:
        base = {n: [json.loads(l) for l in open(os.path.join(a.base_sft, n + ".jsonl"))] for n in ("train", "val")}
        train = base["train"] + train; val = base["val"] + val
    rnd.shuffle(train)
    os.makedirs(a.out, exist_ok=True)
    for name, rs in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(dict(id=r["id"], kind=r["kind"], scope=r["scope"], input=r["input"], target=r["target"],
                                   vocab=r.get("vocab") or []),
                                   ensure_ascii=False) + "\n")
    noop = sum(norm_words(r["input"]) == norm_words(r["target"]) for r in train)
    with_vocab = sum(bool(r.get("vocab")) for r in train)
    stats = dict(labeled=len(rows), kept=len(good), dropped=dict(why), train=len(train), val=len(val),
                 train_kind=dict(collections.Counter(r["kind"] for r in train)),
                 train_scope=dict(collections.Counter(r["scope"] for r in train)), train_word_noop=noop, train_with_vocab=with_vocab,
                 **({"base_sft": a.base_sft, "delta_train": delta_n} if a.base_sft else {}))
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
