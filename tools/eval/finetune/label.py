#!/usr/bin/env python3
"""Step 1c (pod, vLLM): label model inputs with the teacher.

Inputs are what the student sees in the app: the RulesCleaner pre-pass applied to the ASR text, either the whole dictation
or one live-cleanup unit (pieces grouped like Pieces.units: a piece that starts with "no", "and", "but", "so", ... joins the
one before). Output labeled.jsonl: {id, src_id, scope: whole|unit, kind, input, target, intended}.

  label.py --asr asr.jsonl --model M --out labeled.jsonl [--skip earlier_labeled.jsonl ...]
  label.py --check items.jsonl --model M --out check.jsonl     (teacher check: label {"id","raw"} items, nothing else)
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_eval import rules_clean, strip, strip_wrapping  # noqa: E402
from teacher import teacher_messages  # noqa: E402

CONTINUES = re.compile(r"(?i)^\W*(?:no\b|wait\b|actually\b|sorry\b|scratch that\b|i mean\b|or rather\b|rather\b|make (?:it|that)\b|"
                       r"instead\b|second(?:ly)?\b|third(?:ly)?\b|fourth(?:ly)?\b|fifth(?:ly)?\b|next\b|then\b|finally\b|lastly\b|"
                       r"and\b|but\b|or\b|so\b|because\b|which\b|that\b|plus\b|also\b)")


def units(pieces):  # port of cleanup/Pieces.units (join simplified to a space)
    return [" ".join(pieces[i].strip() for i in g) for g in unit_groups(pieces)]


def unit_groups(pieces):
    """Piece indices of each unit (run 3 uses them to cut the spoken script the same way)."""
    out = []
    for i, p in enumerate(x.strip() for x in pieces):
        if not p: continue
        if out and CONTINUES.search(p): out[-1].append(i)
        else: out.append([i])
    return out


EXTRA = ("vkind", "user", "terms_used", "asked", "soundalike_of")  # run 3 vocab scripts carry these through


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr"); ap.add_argument("--check"); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.92)
    ap.add_argument("--rows-only", action="store_true", help="write the model inputs without teacher labels (run 3 retriever pairs)")
    ap.add_argument("--skip", nargs="*", default=[], help="labeled files whose source dictations are already done")
    a = ap.parse_args()
    rows = []
    if a.check:
        for l in open(a.check):
            it = json.loads(l); rows.append(dict(id=it["id"], input=rules_clean(it["raw"])))
    else:
        done = {json.loads(l)["src_id"] for p in a.skip for l in open(p)}
        for l in open(a.asr):
            it = json.loads(l)
            if it["id"] in done: continue
            base = dict(src_id=it["id"], kind=it["kind"], intended=it["intended"], voice=it["voice"])
            base.update({k: it[k] for k in EXTRA if k in it})
            whole = rules_clean(it["raw"])
            if len(whole.split()) >= 3: rows.append(dict(base, id=it["id"] + "_w", scope="whole", input=whole, spoken=it["spoken"]))
            gs = unit_groups(it["pieces_asr"])
            if len(gs) > 1:
                for j, g in enumerate(gs):
                    u = rules_clean(" ".join(it["pieces_asr"][i].strip() for i in g))
                    if len(u.split()) >= 3:
                        rows.append(dict(base, id=f"{it['id']}_u{j}", scope="unit", input=u,
                                         spoken=" ".join(it["pieces_spoken"][i] for i in g)))
    if a.rows_only:
        with open(a.out, "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("rows", len(rows)); return
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=400)
    res = llm.chat([teacher_messages(r["input"]) for r in rows], sp)
    with open(a.out, "w") as f:
        for r, o in zip(rows, res):
            r["target"] = strip_wrapping(strip(o.outputs[0].text))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("labeled", len(rows))


if __name__ == "__main__":
    main()
