#!/usr/bin/env python3
"""Run 3, step 1d (pod or sandbox, CPU): turn teacher labels of the vocab scripts into contextual-vocabulary SFT rows,
held-out test sets and retriever pairs.

  vocab_data.py --labeled labeled_r3.jsonl --dicts dicts.jsonl --out v3 [--replay labeled.jsonl labeled_r2.jsonl]

Ground truth for names comes from what the speaker said, not from the teacher: the teacher (deletion-only, "never guess names")
labels the Parakeet transcript, and each dictionary term the TTS actually read (found in the spoken script or unit) is aligned to
the label and its span is replaced by the term's exact spelling. Rows whose alignment is ambiguous are dropped, and whole-dictation
rows must end up with every term as often as in `intended`.

Categories (the plan's mix, by row): fix (term misrecognized, shown, must be corrected), keep (term recognized, shown, kept),
irrelevant / soundalike (no term said; candidates shown, mostly sound-alikes; nothing may be substituted), competing (a term and a
sound-alike other term both shown; only the said one), restart (self-corrections/restarts involving names), empty (no candidates:
the label is NOT patched, the model must not guess). Candidate lists: 1-8 entries, said terms plus the speaker's other entries
closest in spelling to the transcript (data generation only; the app's retrieval is the learned retriever).

Whole speakers are held out (15%); their terms that no training speaker has are held-out entities, and every training script
that mentions one is dropped, so the names test can report accuracy on entities never seen in training (`unseen`). Outputs in --out: labeled_v3.jsonl (train rows for build_sft), test_names.jsonl, pc_test.jsonl
(preservation challenge, held out), pairs_train.jsonl / pairs_test.jsonl (retriever), stats.json.
"""
import argparse, collections, difflib, json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from run_eval import norm_words  # noqa: E402

PRES = {"negation", "contrast", "amount", "repeat_intent", "quoted", "pausefix", "perfect"}
MIX = {"fix": 0.30, "irrelevant": 0.10, "soundalike": 0.10, "keep": 0.15, "competing": 0.10, "restart": 0.10, "empty": 0.15}


def ntok(core):
    """normalized token and possessive suffix: "Kushagra's," -> ("kushagra", "'s")"""
    c = core.replace("\u2019", "'")
    suf = ""
    if c.lower().endswith("'s") and len(c) > 2: suf, c = c[-2:], c[:-2]
    return re.sub(r"[^a-z0-9]", "", c.lower()), suf


def tokens(text):
    """whitespace tokens split into (lead, core, trail); norm list of non-empty normalized cores with their token index"""
    toks = []
    for t in text.split():
        m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", t, re.S)
        toks.append(list(m.groups()))
    norm, idx = [], []
    for i, (_, core, _) in enumerate(toks):
        n, _ = ntok(core)
        if n: norm.append(n); idx.append(i)
    return toks, norm, idx


def term_norm(term): return [n for n in (ntok(w)[0] for w in term.split()) if n]


def find_occ(norm, terms):
    """occurrences of dictionary terms in a normalized token list, longest terms first, non-overlapping: [(a, b, term)]"""
    used = [False] * len(norm); occ = []
    for term in sorted(terms, key=lambda t: -len(term_norm(t))):
        tn = term_norm(term)
        if not tn: continue
        L = len(tn)
        for a in range(len(norm) - L + 1):
            if norm[a:a + L] == tn and not any(used[a:a + L]):
                occ.append((a, a + L, term)); used[a:a + L] = [True] * L
    # a term TTS read as one word may be written as one token in the label but several in spoken, or the reverse: also match joined
    for term in terms:
        tj = "".join(term_norm(term))
        if len(term_norm(term)) > 1 or len(tj) < 4: continue
        for L in (2, 3):
            for a in range(len(norm) - L + 1):
                if "".join(norm[a:a + L]) == tj and not any(used[a:a + L]):
                    occ.append((a, a + L, term)); used[a:a + L] = [True] * L
    return sorted(occ)


def patch(target, spoken, terms):
    """Replace each term occurrence of `spoken` with the term's spelling at its aligned place in `target`.
    Returns (patched, [occurrence dicts: term, status in correct|fixed|deleted|messy, heard, span]), or None on a hard failure."""
    toks, tn, tidx = tokens(target)
    _, sn, _ = tokens(spoken)
    occ = find_occ(sn, terms)
    if not occ: return target, []
    ops = difflib.SequenceMatcher(None, sn, tn, autojunk=False).get_opcodes()
    res, repl = [], []
    for a, b, term in occ:
        ov = [o for o in ops if (o[1] < b and o[2] > a) or (o[0] == "insert" and a < o[1] < b)]
        if not ov or all(o[0] == "delete" for o in ov):
            res.append(dict(term=term, status="deleted")); continue
        I1, I2 = min(o[1] for o in ov), max(o[2] for o in ov)
        J1, J2 = min(o[3] for o in ov), max(o[4] for o in ov)
        if J2 <= J1: res.append(dict(term=term, status="deleted")); continue
        if I1 < a or I2 > b:
            # the block also holds neighbouring spoken words: pick the target sub-span that spells most like the term,
            # and only if the leftover target words can be explained by the extra spoken words
            extra = (a - I1) + (I2 - b)
            tj = "".join(term_norm(term)); best = None
            for x in range(J1, J2):
                for y in range(x + 1, min(J2, x + 4) + 1):
                    r = difflib.SequenceMatcher(None, tj, "".join(tn[x:y]), autojunk=False).ratio()
                    if (J2 - J1) - (y - x) <= extra and (best is None or r > best[0]): best = (r, x, y)
            if not best or best[0] < 0.45: res.append(dict(term=term, status="messy")); continue
            J1, J2 = best[1], best[2]
        k1, k2 = tidx[J1], tidx[J2 - 1]
        heard = " ".join(toks[k][1] for k in range(k1, k2 + 1))
        hc = heard[:-2] if heard.replace("\u2019", "'").endswith("'s") and not term.endswith("s") else heard
        st = "correct" if hc == term else "fixed"
        res.append(dict(term=term, status=st, heard=heard, span=[J1, J2], heard_norm=" ".join(tn[J1:J2])))
        repl.append((k1, k2, term))
    if any(r["status"] == "messy" for r in res): return None
    repl.sort()
    for (p1, p2, _), (q1, _, _) in zip(repl, repl[1:]):
        if q1 <= p2: return None  # two terms aligned onto overlapping target words
    out = [list(t) for t in toks]
    for k1, k2, term in sorted(repl, reverse=True):
        lead, trail = out[k1][0], out[k2][2]
        suf = ntok(out[k2][1])[1]
        out[k1:k2 + 1] = [[lead, term + suf, trail]]
    return " ".join(l + c + t for l, c, t in out), res


def count_term(text, term):
    _, n, _ = tokens(text); return sum(1 for a, b, t in find_occ(n, [term]) if t == term)


def windows(norm, maxw=4):
    return [(i, j) for i in range(len(norm)) for j in range(i + 1, min(len(norm), i + maxw) + 1)]


def bigrams(w): return {w[i:i + 2] for i in range(len(w) - 1)} or {w}


def closest(entries, transcript, k, rnd, exclude):
    """the speaker's other entries ranked by how much they spell like some window of the transcript (character-bigram Dice;
    data generation only)"""
    _, n, _ = tokens(transcript)
    ws = [bigrams("".join(n[i:j])) for i, j in windows(n, 3)]
    sc = []
    for e in entries:
        if e in exclude: continue
        tj = "".join(term_norm(e))
        if not tj: continue
        b = bigrams(tj)
        s = max((2 * len(b & w) / (len(b) + len(w)) for w in ws), default=0)
        sc.append((s + rnd.random() * 0.15, e))
    sc.sort(reverse=True)
    return [e for _, e in sc[:k]]


def candidates(row, said, dic, conf, rnd, cat):
    entries = [e["term"] for e in dic]
    k = rnd.choices(range(1, 9), [10, 12, 14, 18, 12, 12, 10, 12])[0]
    k = max(k, len(said) + (1 if cat in ("competing", "soundalike") else 0))
    c = list(said)
    if cat == "competing" or (said and rnd.random() < 0.5):
        c += [conf[s] for s in said if conf.get(s) and conf[s] not in c]
    if cat == "soundalike" and row.get("soundalike_of") in entries and row["soundalike_of"] not in c: c.append(row["soundalike_of"])
    c += closest(entries, row["input"], max(0, k - len(c)), rnd, set(c))
    c = c[:max(k, len(said) + 1)]
    rnd.shuffle(c)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True); ap.add_argument("--dicts", required=True); ap.add_argument("--out", default="v3")
    ap.add_argument("--replay", nargs="*", default=[]); ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--n-vocab", type=int, default=18000); ap.add_argument("--pres-cand", type=float, default=0.2)
    ap.add_argument("--max-per-term", type=int, default=40, help="cap training rows per said term (popular generated names)")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dicts = {d["user"]: d for d in map(json.loads, open(a.dicts))}
    users = sorted(dicts); rnd.shuffle(users)
    test_users = set(users[: int(len(users) * a.test_frac)])
    train_terms = {e["term"].lower() for u in users if u not in test_users for e in dicts[u]["entries"]}
    # held-out entities: the test speakers' terms that no training speaker has (the generator repeats some popular names across
    # many speakers; those stay seen and are reported apart from the unseen ones)
    held = {e["term"].lower() for u in test_users for e in dicts[u]["entries"]} - train_terms
    held_re = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(h) for h in sorted(held, key=len, reverse=True)) + r")(?![a-z0-9])") if held else None
    replay_words = set()
    for p in a.replay:
        for l in open(p): replay_words |= set(norm_words(json.loads(l)["target"]))
    rows = [json.loads(l) for l in open(a.labeled)]
    for r in rows: r.setdefault("target", r["input"])  # --labeled may be unlabeled model inputs (pairs only)
    st = collections.Counter()

    # -------- preservation rows: train (p_) and the held-out challenge set (pc_) --------
    pres_train, pc = [], []
    for r in rows:
        if r["kind"] not in PRES: continue
        if r["src_id"].startswith("pc_"):
            if r["scope"] == "whole": pc.append(dict(id=r["id"], kind=r["kind"], input=r["input"], target=r["target"], intended=r["intended"]))
            continue
        v = []
        if rnd.random() < a.pres_cand:  # irrelevant candidates from a random training speaker: candidates never license edits
            d = dicts[rnd.choice([u for u in users if u not in test_users])]
            v = rnd.sample([e["term"] for e in d["entries"]], rnd.randint(1, 6))
        pres_train.append(dict(r, vocab=v))

    # -------- vocab rows --------
    term_rows = collections.Counter()
    built = collections.defaultdict(list); test = []; pairs_tr, pairs_te = [], []
    for r in rows:
        if r["kind"] != "vocab": continue
        u = r["user"]; dic = dicts.get(u)
        if not dic: continue
        entries = [e["term"] for e in dic["entries"]]
        conf = {e["term"]: e["confusable"] for e in dic["entries"] if e["confusable"]}
        is_test = u in test_users
        text_l = (r["spoken"] + " " + r["intended"]).lower()
        if not is_test and held_re and held_re.search(text_l):
            st["train_dropped_mentions_heldout"] += 1; continue
        p = patch(r["target"], r["spoken"], entries)
        if p is None: st["drop_align"] += 1; continue
        patched, occ = p
        if any(o["status"] == "deleted" for o in occ) and r.get("vkind") != "restart" and r["scope"] == "unit":
            st["drop_deleted_unit"] += 1; continue
        if r["scope"] == "whole":
            said_terms = {o["term"] for o in occ}
            if any(count_term(patched, t) != count_term(r["intended"], t) for t in said_terms | {t for t in entries if t.lower() in r["intended"].lower()}):
                st["drop_count_vs_intended"] += 1; continue
        said = sorted({o["term"] for o in occ if o["status"] in ("correct", "fixed")})
        fixed = any(o["status"] == "fixed" for o in occ)
        vk = r.get("vkind")
        if said: cat = "competing" if vk == "compete" else "restart" if vk == "restart" else "fix" if fixed else "keep"
        else: cat = "soundalike" if vk == "soundalike" else "irrelevant"
        # retriever pairs come from the model INPUT (the transcript the retriever sees in the app), aligned the same way
        pi = patch(r["input"], r["spoken"], entries)
        if pi is not None:
            _, tn, _ = tokens(r["input"])
            for o in pi[1]:
                if o["status"] in ("correct", "fixed"):
                    (pairs_te if is_test else pairs_tr).append(dict(heard=o["heard_norm"], term=o["term"], user=u, ctx=tn, span=o["span"],
                                                                   fixed=o["status"] == "fixed", id=r["id"]))
        base = dict(id=r["id"], src_id=r["src_id"], kind="vocab_" + cat, scope=r["scope"], input=r["input"], intended=r["intended"],
                    target=patched, unpatched=r["target"], user=u, said=said, fixed=fixed, vkind=vk)
        if is_test:
            if r["scope"] == "whole":
                test.append(dict(base, cat=cat, vocab=candidates(r, said, dic["entries"], conf, rnd, cat), dictionary=entries,
                                 unseen=[t for t in said if t.lower() not in train_terms and not set(norm_words(t)) <= replay_words]))
            continue
        if said and any(term_rows[t] >= a.max_per_term for t in said): st["train_capped_popular_term"] += 1; continue
        for t in said: term_rows[t] += 1
        built[cat].append(base)
    # empty-context rows: a mix of every category, unpatched (the model must not guess a spelling it was not given)
    for cat in built: rnd.shuffle(built[cat])
    n = a.n_vocab; out = []
    quota = {c: int(MIX[c] * n) for c in MIX}
    pool_empty = []
    for cat in ("fix", "keep", "competing", "restart", "irrelevant", "soundalike"):
        take = built[cat][: quota[cat]]
        pool_empty += built[cat][quota[cat]:]
        for b in take:
            dic = dicts[b["user"]]["entries"]; conf = {e["term"]: e["confusable"] for e in dic if e["confusable"]}
            out.append(dict(b, vocab=candidates(b, b["said"], dic, conf, rnd, cat)))
    rnd.shuffle(pool_empty)
    for b in pool_empty[: quota["empty"]]:
        out.append(dict(b, kind="vocab_empty", vocab=[], target=b["unpatched"]))
    st.update({f"avail_{c}": len(v) for c, v in built.items()})
    st.update({f"train_{k}": v for k, v in collections.Counter(r["kind"] for r in out).items()})

    with open(os.path.join(a.out, "labeled_v3.jsonl"), "w") as f:
        for r in out + pres_train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # names test: stratified, whole dictations of held-out speakers
    rnd.shuffle(test); per = {"fix": 160, "keep": 60, "competing": 60, "restart": 50, "soundalike": 60, "irrelevant": 60}
    tsel = []
    for c, k in per.items():  # items whose said terms include an unseen entity first
        tsel += sorted([t for t in test if t["cat"] == c], key=lambda t: not t["unseen"])[:k]
    for name, rs in (("test_names", tsel), ("pc_test", pc), ("pairs_train", pairs_tr), ("pairs_test", pairs_te)):
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = dict(st); st.update(dict(users=len(users), test_users=len(test_users), heldout_terms=len(held), pres_train=len(pres_train), pc_test=len(pc),
                   test_avail=dict(collections.Counter(t["cat"] for t in test)), test_names=len(tsel),
                   test_unseen_entities=len({e for t in tsel for e in t["unseen"]}), test_entities=len({e for t in tsel for e in t["said"]}),
                   pairs_train=len(pairs_tr), pairs_test=len(pairs_te), pairs_train_fixed=sum(p["fixed"] for p in pairs_tr)))
    json.dump(st, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
