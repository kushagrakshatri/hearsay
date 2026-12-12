#!/usr/bin/env python3
"""Run 3 evals (sandbox CPU, the app's llama.cpp twin hearsay_llm, 2 threads, greedy, cap words*2+32, sanity fallback):

  names  held-out synthetic names test (v3/test_names.jsonl: whole dictations of speakers none of whose terms were trained on)
  pres   preservation challenge set (v3/pc_test.jsonl: held-out negation / contrast-vs-correction / amount / intended-repeat /
         quoted / correction-after-pause / already-perfect dictations)

  eval_vocab.py --set names --model NAME=path.gguf --mode none|oracle|retr|sa [--retr retr_lists.json] [--spec 3,3] --out DIR
  modes: none   = the transcript only (run 1/2 prompt)
         sa     = transcript only, then the app's SoundAlike.fix respell with the speaker's whole dictionary (today's app)
         oracle = the candidate block built like training (said terms + the speaker's closest-spelled other entries, 1-8)
         retr   = the learned retriever's top-k from the speaker's whole dictionary (--retr file: {id: [terms]})
Scores only ids and numbers to stdout; per-item outputs go to --out (synthetic text only).
"""
import argparse, collections, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import run_eval as R  # noqa: E402
from build_sft import SYSTEM, user_text  # noqa: E402
BAKEOFF = os.environ.get("BAKEOFF_DIR", os.path.join(HERE, "..", "finetuned_bakeoff"))
THINK_OFF = "<think>\n\n</think>\n\n"
NEG = re.compile(r"^(?:not|no|never|nor|none|nobody|nothing|neither|cannot)$|n't$")
NUMW = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
            "nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion half quarter point "
            "percent first second third fourth fifth sixth seventh eighth ninth tenth twelfth twentieth thirtieth").split())
FILL = {"um", "uh", "er", "mm", "hmm", "mm-hmm"}


def exact_count(text, term):
    return len(re.findall(r"(?<![\w])" + re.escape(term) + r"(?![\w])", text))


def score_names(t, out, shown):
    said = t["said"]; tgt = t["target"]
    ok = [exact_count(out, e) >= max(1, exact_count(tgt, e)) for e in said]
    pool = set(shown) | set(t["dictionary"])
    false_subs = [e for e in pool if e not in said and exact_count(out, e) > exact_count(tgt, e)]
    tw = R.norm_words(tgt); ow = collections.Counter(R.norm_words(out))
    ent_words = {w for e in said for w in R.norm_words(e)}
    need = collections.Counter(w for w in tw if w not in R.STOP and w not in ent_words)
    missing = sum(max(0, c - ow[w]) for w, c in need.items())
    return dict(ent_ok=ok, all_ok=all(ok) if said else None, false_subs=false_subs, wer=R.wer(tgt, out), missing=missing,
                dropped=missing >= 2, unseen_ok=[o for e, o in zip(said, ok) if e in t.get("unseen", [])])


def score_pres(t, out):
    C = collections.Counter
    ic, nc, oc = C(R.norm_words(t["input"])), C(R.norm_words(t["intended"])), C(R.norm_words(out))
    neg_lost = num_lost = missing = 0
    for w in ic:
        need = min(ic[w], nc[w])
        if not need or w in FILL: continue
        lost = max(0, need - oc[w])
        if NEG.search(w): neg_lost += lost
        elif w in NUMW: num_lost += lost
        elif w not in R.STOP: missing += lost
    src = set(ic) | set(nc)
    added = [w for w in oc if w not in src and w not in R.STOP]
    meaning = neg_lost > 0 or num_lost > 0 or missing >= 2 or len(added) >= 2
    return dict(neg_lost=neg_lost, num_lost=num_lost, missing=missing, dropped=missing >= 2, added=len(added) >= 2,
                meaning_error=meaning, wer_intended=R.wer(t["intended"], out), wer_target=R.wer(t["target"], out),
                kept_input=R.norm_words(out) == R.norm_words(t["input"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["names", "pres"]); ap.add_argument("--data", default=None)
    ap.add_argument("--model", required=True); ap.add_argument("--mode", default="none"); ap.add_argument("--retr")
    ap.add_argument("--spec", default="3,3"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--reuse", nargs="*", default=[], help="earlier result files of the SAME model: an item whose shown list is "
                    "identical reuses that output (greedy decoding is deterministic), so threshold sweeps only decode changed items")
    a = ap.parse_args()
    name, path = a.model.split("=", 1)
    data = a.data or os.path.join(HERE, "v3", "test_names.jsonl" if a.set == "names" else "pc_test.jsonl")
    items = [json.loads(l) for l in open(data)]
    if a.limit: items = items[: a.limit]
    retr = json.load(open(a.retr)) if a.retr else {}
    if a.mode == "sa": from soundalike import fix
    cache = {}
    for f in a.reuse:
        for r in json.load(open(f))["rows"]: cache[(r["id"], tuple(r["shown"]))] = r
    reused = 0
    eng = R.Engine(os.path.join(BAKEOFF, "hearsay_llm"), path, a.threads, 1.0, None, a.spec or None)
    pid, _, _ = eng.prefix(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n")
    rows = []; t0 = time.time()
    for t in items:
        inp = t["input"]; words = len(inp.split())
        shown = t["vocab"] if a.mode == "oracle" else retr.get(t["id"], []) if a.mode == "retr" else []
        if words < 3: out = inp; gt = dms = pms = 0
        elif a.mode != "sa" and (t["id"], tuple(shown)) in cache:
            c = cache[(t["id"], tuple(shown))]; out = c["out"]; gt = c["gen_tokens"]; pms, dms = c["ms"], 0; reused += 1
        else:
            cap = words * 2 + 32
            o, pt, pms, gt, dms = eng.complete(pid, cap, f"<|im_start|>user\n{user_text(inp, shown)}<|im_end|>\n<|im_start|>assistant\n{THINK_OFF}")
            c = R.strip_wrapping(R.strip(o))
            out = c if R.looks_sane(inp, c) else inp
        if a.mode == "sa": out = fix(out, t["dictionary"], 5)
        row = dict(id=t["id"], cat=t.get("cat") or t.get("kind"), shown=shown, out=out, ms=pms + dms, gen_tokens=gt)
        row.update(score_names(t, out, shown) if a.set == "names" else score_pres(t, out))
        rows.append(row)
    st = eng.spec_stats() if a.spec else {}
    eng.close()
    summ = summarize(rows, a.set)
    summ.update(model=name, mode=a.mode + a.tag, spec=a.spec, wall_s=round(time.time() - t0), reused=reused, **({"spec_accept": round(st["accepted"] / max(1, st["drafted"]), 3)} if st else {}))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, f"{a.set}_{name}_{a.mode}{a.tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ))


def summarize(rows, kind):
    n = len(rows); ms = sorted(r["ms"] for r in rows)
    base = dict(items=n, mean_ms=round(sum(ms) / n), p90_ms=round(ms[int(n * 0.9) - 1]))
    if kind == "names":
        by = collections.defaultdict(list)
        for r in rows: by[r["cat"]].append(r)
        def acc(rs):
            e = [x for r in rs for x in r["ent_ok"]]
            return round(sum(e) / len(e), 3) if e else None
        unseen = [x for r in rows for x in r["unseen_ok"]]
        base.update(entity_acc=acc(rows), unseen_entity_acc=round(sum(unseen) / max(1, len(unseen)), 3), unseen_n=len(unseen),
                    item_all_entities=sum(bool(r["all_ok"]) for r in rows if r["all_ok"] is not None),
                    items_with_entities=sum(r["all_ok"] is not None for r in rows),
                    false_sub_items=sum(bool(r["false_subs"]) for r in rows), dropped=sum(r["dropped"] for r in rows),
                    wer=round(sum(r["wer"] for r in rows) / n, 3),
                    by_cat={c: dict(n=len(rs), entity_acc=acc(rs), false_sub_items=sum(bool(r["false_subs"]) for r in rs),
                                    wer=round(sum(r["wer"] for r in rs) / len(rs), 3)) for c, rs in sorted(by.items())})
    else:
        by = collections.defaultdict(list)
        for r in rows: by[r["cat"]].append(r)
        f = lambda rs, k: sum(bool(r[k]) for r in rs)
        base.update(meaning_errors=f(rows, "meaning_error"), neg_lost_items=sum(r["neg_lost"] > 0 for r in rows),
                    num_lost_items=sum(r["num_lost"] > 0 for r in rows), dropped=f(rows, "dropped"), added=f(rows, "added"),
                    wer_intended=round(sum(r["wer_intended"] for r in rows) / n, 3), wer_target=round(sum(r["wer_target"] for r in rows) / n, 3),
                    by_kind={c: dict(n=len(rs), meaning_errors=f(rs, "meaning_error"), neg_lost=sum(r["neg_lost"] > 0 for r in rs),
                                     num_lost=sum(r["num_lost"] > 0 for r in rs), dropped=f(rs, "dropped"),
                                     wer_intended=round(sum(r["wer_intended"] for r in rs) / len(rs), 3)) for c, rs in sorted(by.items())})
    return base


if __name__ == "__main__":
    main()
