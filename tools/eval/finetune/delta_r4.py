#!/usr/bin/env python3
"""Run 4 (sandbox CPU, needs torch for the retriever): turn teacher labels of the run 4 scripts into the delta SFT rows.

  delta_r4.py --labeled labeled_r4.jsonl --dicts dicts.jsonl --retr retr2/retriever.pt --exclude-users v4/test_users.txt \
              --k 4 --min-score 0.55 --out v4/labeled_r4d.jsonl

- ramble_aside / ramble_pair rows (gen_scripts.py BANK4) pass through unchanged, with no candidate block.
- vocab rows (gen_vocab.py --vkind-mix soundalike/compete_none/compete) of TRAINING speakers only (the names test's held-out
  speakers are excluded, and any row mentioning a held-out-only term is dropped, as in vocab_data.py). Names are patched into the
  label exactly as vocab_data.py does. The candidate block is what the app would show: the learned retriever's top k over the
  speaker's whole dictionary, gated at --min-score (the run 4 threshold), plus the entry the row is a negative for, forced in
  (soundalike: the entry whose everyday sound-alike was said; compete_none: that entry and its confusable; compete: the said term
  and its confusable; a piece of a compete dictation without the said term shows the pair with neither said), so every row
  shows the hard case. Categories: vocab_soundalike, vocab_compete_none (nothing said, nothing may
  be substituted), vocab_competing (only the said one of a pair). Rows whose script used a personal word it was told not to are dropped.
"""
import argparse, collections, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from vocab_data import patch, count_term  # noqa: E402
from run_eval import norm_words  # noqa: E402

RAMBLE = {"ramble_aside", "ramble_pair"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True); ap.add_argument("--dicts", required=True); ap.add_argument("--retr", required=True)
    ap.add_argument("--exclude-users", required=True); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--min-score", type=float, default=0.0); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--easy-unit-keep", type=float, default=0.3, help="keep this fraction of negative unit rows whose own retriever "
                    "list would not show the entry (pieces without the sound-alike: little signal)")
    a = ap.parse_args()
    import torch
    import retriever as RT
    torch.set_num_threads(2)
    model = RT.load(torch, a.retr)
    rnd = random.Random(a.seed)
    dicts = {d["user"]: d for d in map(json.loads, open(a.dicts))}
    test_users = set(open(a.exclude_users).read().split())
    train_terms = {e["term"].lower() for u, d in dicts.items() if u not in test_users for e in d["entries"]}
    held = {e["term"].lower() for u in test_users if u in dicts for e in dicts[u]["entries"]} - train_terms
    held_re = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(h) for h in sorted(held, key=len, reverse=True)) + r")(?![a-z0-9])")
    st = collections.Counter(); out = []
    for r in map(json.loads, open(a.labeled)):
        if r["kind"] in RAMBLE:
            out.append(dict(r, vocab=[])); st["ramble_" + r["scope"]] += 1; continue
        if r["kind"] != "vocab": st["skip_kind"] += 1; continue
        u = r["user"]
        if u in test_users or u not in dicts: st["drop_test_user"] += 1; continue
        if held_re.search((r["spoken"] + " " + r["intended"]).lower()): st["drop_mentions_heldout"] += 1; continue
        dic = dicts[u]["entries"]; entries = [e["term"] for e in dic]
        conf = {e["term"]: e["confusable"] for e in dic if e["confusable"]}
        p = patch(r["target"], r["spoken"], entries)
        if p is None: st["drop_align"] += 1; continue
        patched, occ = p
        said = sorted({o["term"] for o in occ if o["status"] in ("correct", "fixed")})
        vk = r.get("vkind")
        if any(o["status"] == "deleted" for o in occ): st["drop_deleted"] += 1; continue
        if vk in ("soundalike", "compete_none"):
            if said: st["drop_negative_said_a_term"] += 1; continue
            cat = vk; force = [r["soundalike_of"]] + ([conf[r["soundalike_of"]]] if vk == "compete_none" and conf.get(r["soundalike_of"]) else [])
        elif vk == "compete":
            if len(said) > 1: st["drop_compete_two_said"] += 1; continue
            if said: cat = "competing"; force = said + ([conf[said[0]]] if conf.get(said[0]) else [])
            else:  # a piece of the dictation without the said term: neither of the pair is said here, both are shown
                t0 = (r.get("asked") or [None])[0]
                if t0 not in entries: st["drop_compete_unknown"] += 1; continue
                cat = "compete_none"; force = [t0] + ([conf[t0]] if conf.get(t0) else [])
        else: st["skip_vkind_" + str(vk)] += 1; continue
        if r["scope"] == "whole" and any(count_term(patched, t) != count_term(r["intended"], t) for t in set(said) | set(force)):
            st["drop_count_vs_intended"] += 1; continue
        with torch.no_grad():
            shown = RT.retrieve(torch, model, r["input"], entries, a.k, a.min_score)
        hard = force[0] in shown  # the retriever itself would show the entry this row is a negative for
        if cat != "competing" and r["scope"] == "unit" and not hard and rnd.random() > a.easy_unit_keep:
            st["skip_easy_unit"] += 1; continue
        st["retr_shows_forced"] += hard
        c = list(dict.fromkeys(shown + [f for f in force if f in entries]))[:8]
        rnd.shuffle(c)
        out.append(dict(id=r["id"], src_id=r["src_id"], kind="vocab_" + cat, scope=r["scope"], input=r["input"], intended=r["intended"],
                        target=patched, unpatched=r["target"], user=u, said=said, vkind=vk, vocab=c))
        st[f"vocab_{cat}_{r['scope']}"] += 1
    with open(a.out, "w") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st["rows"] = len(out)
    print(json.dumps(dict(st)))


if __name__ == "__main__":
    main()
