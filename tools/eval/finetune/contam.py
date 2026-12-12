#!/usr/bin/env python3
"""Contamination guard (sandbox): drop synthetic scripts that share a word n-gram with the eval sets (eval45 and Kush's private
real set), and check a pattern bank the same way. Prints counts and ids only, never eval text.

  contam.py --scripts in.jsonl --out kept.jsonl [--n 5] [--also held_out.jsonl ... --also-n 8]
  contam.py --bank            (checks gen_scripts.BANK2, BANK3 and BANK4 at n=4)
"""
import argparse, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BAKEOFF = os.environ.get("BAKEOFF_DIR", os.path.join(HERE, "..", "finetuned_bakeoff"))


def words(s): return re.findall(r"[a-z0-9']+", s.lower())
def grams(s, n): w = words(s); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def eval_grams(n):
    g = set()
    for l in open(os.path.join(HERE, "..", "cleanup_eval.jsonl")):
        if l.strip(): it = json.loads(l); g |= grams(it["raw"], n) | grams(it.get("expected", ""), n)
    p = os.path.join(BAKEOFF, "data", "real_set.jsonl")
    for l in open(p):
        if l.strip():
            it = json.loads(l)
            for k in ("raw", "gold", "typed", "edited_final"): g |= grams(it.get(k) or "", n)
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scripts"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--bank", action="store_true")
    ap.add_argument("--also", nargs="*", default=[], help="extra held-out jsonl sets (run 4: v3/test_names.jsonl, v3/pc_test.jsonl): "
                    "their input/intended/target n-grams count as eval text too")
    ap.add_argument("--also-n", type=int, default=8, help="n for the --also sets: synthetic held-out text shares many generic 5-grams "
                    "with any new synthetic text, so only longer overlaps (near-duplicates) count there")
    a = ap.parse_args()
    if a.bank:
        sys.path.insert(0, HERE); from gen_scripts import BANK2, BANK3, BANK4
        eg = eval_grams(4); hits = [(k, i) for k, v in {**BANK2, **BANK3, **BANK4}.items() for i, x in enumerate(v) if grams(x, 4) & eg]
        print("bank phrases sharing a 4-gram with eval sets:", hits); return
    eg = eval_grams(a.n); kept = drop = drop_also = 0; ag = set()
    for p in a.also:
        for l in open(p):
            it = json.loads(l); ag |= set().union(*(grams(it.get(k) or "", a.also_n) for k in ("input", "intended", "target")))
    with open(a.out, "w") as f:
        for l in open(a.scripts):
            it = json.loads(l)
            if grams(it["spoken"], a.n) & eg or grams(it["intended"], a.n) & eg: drop += 1; continue
            if ag and (grams(it["spoken"], a.also_n) & ag or grams(it["intended"], a.also_n) & ag): drop_also += 1; continue
            f.write(l); kept += 1
    print(json.dumps(dict(kept=kept, dropped_overlap=drop, n=a.n, **({"dropped_also": drop_also, "also_n": a.also_n} if a.also else {}))))


if __name__ == "__main__":
    main()
