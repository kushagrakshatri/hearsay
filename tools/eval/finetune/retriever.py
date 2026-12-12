#!/usr/bin/env python3
"""Run 3: a tiny learned retriever that picks which personal-dictionary entries to show the cleanup model.

A character CNN encodes (a) the whole Parakeet transcript once, from which every 1-4 word window gets an embedding by pooling the
character positions it covers, and (b) each dictionary entry on its own (entries are encoded once, when the dictionary changes).
An entry's score is its best cosine against any window; the top k entries go into the "Relevant vocabulary:" block.
Trained contrastively on the generated corruption pairs (what Parakeet heard <-> the term the speaker said), two ways:
window -> entries (in-batch + the speaker's hard negatives: the confusable entry and the entries spelled most like it) and
entry -> windows of its own transcript (the heard window vs every non-overlapping window). Nothing hand-written decides a match.

  retriever.py train --pairs v3/pairs_train.jsonl --dicts dicts.jsonl --out retr [--epochs 12]
  retriever.py eval  --model retr/retriever.pt --test v3/test_names.jsonl [--pairs-test v3/pairs_test.jsonl] [--big 100]
  retriever.py lists --model retr/retriever.pt --test v3/test_names.jsonl --k 6 [--min-score 0.45] [--margin 0.3] --out retr_lists.json
  retriever.py export --model retr/retriever.pt --out retr   (ONNX: encode_text(chars) -> per-char features; see README in RESULTS)
"""
import argparse, json, math, os, random, re, sys, time
import numpy as np

CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'.-&+"
CID = {c: i + 2 for i, c in enumerate(CHARS)}  # 0 pad, 1 unknown
MAXW = 4


def enc_chars(s):
    return [CID.get(c, 1) for c in s.lower().replace("\u2019", "'")]


def ctx_layout(tokens):
    """text = tokens joined by spaces; (start, end) char offsets of each token"""
    offs, p = [], 0
    for t in tokens:
        offs.append((p, p + len(t))); p += len(t) + 1
    return " ".join(tokens), offs


def win_list(n, maxw=MAXW):
    return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + maxw) + 1)]


def build_model(torch, dim=128, emb=32, hid=128):
    nn = torch.nn

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(CHARS) + 2, emb, padding_idx=0)
            self.c1 = nn.Conv1d(emb, hid, 3, padding=1); self.c2 = nn.Conv1d(hid, hid, 3, padding=1); self.c3 = nn.Conv1d(hid, hid, 5, padding=2)
            self.proj = nn.Linear(2 * hid, dim)

        def feats(self, ids):  # (B, L) -> (B, L, hid) per-character features
            # padding is zeroed after every layer, so a text's features do not depend on how long the batch it was padded to is
            # (the app encodes one text at a time)
            m = (ids > 0).unsqueeze(1).float()
            x = self.emb(ids).transpose(1, 2)
            x = torch.relu(self.c1(x)) * m; x = (x + torch.relu(self.c2(x))) * m; x = (x + torch.relu(self.c3(x))) * m
            return x.transpose(1, 2)

        def pool(self, f, mask):  # f (N, L, hid), mask (N, L) -> (N, dim) unit vectors
            m = mask.unsqueeze(-1)
            mx = (f + (m - 1) * 1e4).max(1).values
            mean = (f * m).sum(1) / m.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(self.proj(torch.cat([mx, mean], -1)), dim=-1)

        def entries(self, ids):
            return self.pool(self.feats(ids), (ids > 0).float())

    class M(nn.Module):
        def __init__(self):
            super().__init__(); self.enc = Enc(); self.logt = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    return M()


def pad(seqs, L=None):
    L = L or max(1, max(len(s) for s in seqs))
    return np.array([s[:L] + [0] * (L - len(s[:L])) for s in seqs], dtype=np.int64)


def crop(ex, rnd, keep=24):
    """crop a long transcript around the heard window (training only)"""
    toks, (a, b) = ex["ctx"], ex["span"]
    lo = max(0, a - rnd.randint(4, keep)); hi = min(len(toks), b + rnd.randint(4, keep))
    return toks[lo:hi], (a - lo, b - lo)


def window_vecs(torch, model, ctx_tokens_list, wins_list):
    """encode each transcript once; pool each requested window. returns list of (n_wins, dim) tensors"""
    texts, offs = zip(*[ctx_layout(t) for t in ctx_tokens_list])
    ids = torch.tensor(pad([enc_chars(t) for t in texts]), device=next(model.parameters()).device)
    f = model.enc.feats(ids)
    out = []
    L = ids.shape[1]; ar = torch.arange(L, device=ids.device)
    for b, (o, wins) in enumerate(zip(offs, wins_list)):
        st = torch.tensor([o[i][0] for i, _ in wins], device=ids.device); en = torch.tensor([o[j - 1][1] for _, j in wins], device=ids.device)
        mask = ((ar[None, :] >= st[:, None]) & (ar[None, :] < en[:, None])).float()
        out.append(model.enc.pool(f[b].unsqueeze(0).expand(len(wins), -1, -1), mask))
    return out


def train(a):
    import torch
    rnd = random.Random(0); torch.manual_seed(0)
    pairs = [json.loads(l) for l in open(a.pairs)]
    dicts = {d["user"]: [e["term"] for e in d["entries"]] for d in map(json.loads, open(a.dicts))}
    conf = {(d["user"], e["term"]): e["confusable"] for d in map(json.loads, open(a.dicts)) for e in d["entries"] if e["confusable"]}
    import difflib
    def hard_negs(p, k=4):
        ents = [e for e in dicts[p["user"]] if e != p["term"]]
        sc = sorted(ents, key=lambda e: -difflib.SequenceMatcher(None, e.lower(), p["term"].lower()).ratio())
        out = [conf[(p["user"], p["term"])]] if (p["user"], p["term"]) in conf else []
        return (out + [e for e in sc if e not in out])[:k]
    for p in pairs: p["neg"] = hard_negs(p)
    rnd.shuffle(pairs)
    nval = min(1500, len(pairs) // 10); val, tr = pairs[:nval], pairs[nval:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(torch).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 128; steps = a.epochs * (len(tr) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    F = torch.nn.functional
    step = 0
    for ep in range(a.epochs):
        rnd.shuffle(tr); model.train(); tl = 0
        for k in range(0, len(tr) - bs + 1, bs):
            b = tr[k:k + bs]
            ctxs, wins = [], []
            for ex in b:
                toks, (s0, s1) = crop(ex, rnd)
                neg = [w for w in win_list(len(toks)) if w[1] <= s0 or w[0] >= s1]
                neg = rnd.sample(neg, min(24, len(neg)))
                ctxs.append(toks); wins.append([(s0, s1)] + neg)
            wv = window_vecs(torch, model, ctxs, wins)
            terms = list(dict.fromkeys([ex["term"] for ex in b] + [n for ex in b for n in ex["neg"]]))
            tid = {t: i for i, t in enumerate(terms)}
            tv = model.enc.entries(torch.tensor(pad([enc_chars(t) for t in terms]), device=dev))
            scale = model.logt.exp().clamp(max=100)
            pos = torch.stack([w[0] for w in wv])
            la = F.cross_entropy(scale * pos @ tv.T, torch.tensor([tid[ex["term"]] for ex in b], device=dev))
            lb = sum(F.cross_entropy((scale * (w @ tv[tid[ex["term"]]])).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
                     for w, ex in zip(wv, b)) / len(b)
            loss = la + lb
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1; tl += loss.item()
        r = quick_val(torch, model, val, dicts)
        print(f"epoch {ep} loss {tl / max(1, len(tr) // bs):.3f} val@1 {r[0]:.3f} val@4 {r[1]:.3f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, "retriever.pt"))
    print("saved")


def quick_val(torch, model, val, dicts):
    model.eval(); h1 = h4 = 0
    with torch.no_grad():
        for ex in val[:600]:
            ents = dicts[ex["user"]]
            s = scores(torch, model, ex["ctx"], ents)
            rank = sorted(range(len(ents)), key=lambda i: -s[i]); top = [ents[i] for i in rank]
            h1 += ex["term"] in top[:1]; h4 += ex["term"] in top[:4]
    model.train(); n = min(600, len(val)); return h1 / n, h4 / n


def scores(torch, model, ctx_tokens, entries, ent_vecs=None):
    if not ctx_tokens: return [0.0] * len(entries)
    wins = win_list(len(ctx_tokens))
    wv = window_vecs(torch, model, [ctx_tokens], [wins])[0]
    dev = next(model.parameters()).device
    tv = ent_vecs if ent_vecs is not None else model.enc.entries(torch.tensor(pad([enc_chars(t) for t in entries]), device=dev))
    return (wv @ tv.T).max(0).values.tolist()


def norm_tokens(text):
    return [n for n in (re.sub(r"[^a-z0-9]", "", w.lower().replace("\u2019", "'")) for w in text.split()) if n]


def load(torch, path):
    m = build_model(torch); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m


def gate(ranked, k=8, min_score=0.0, margin=None):
    """ranked: [(entry, score)] best first -> the entries to show: top k, each scoring >= min_score and (if margin) within
    margin of the best. Run 4 setting: k=4, min_score=0.45 (RESULTS.md, run 4 threshold sweep)."""
    if not ranked: return []
    top = ranked[0][1]
    return [e for e, x in ranked[:k] if x >= min_score and (margin is None or x >= top - margin)]


def retrieve(torch, model, transcript, entries, k=8, min_score=0.0, margin=None):
    s = scores(torch, model, norm_tokens(transcript), entries)
    ranked = sorted(zip(entries, s), key=lambda x: -x[1])
    return gate(ranked, k, min_score, margin)


def evaluate(a):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from soundalike import matches
    model = load(torch, a.model)
    test = [json.loads(l) for l in open(a.test)]
    rnd = random.Random(1)
    pool = sorted({e for t in test for e in t["dictionary"]})
    res = {}
    for mode in ("dict", "big"):
        hits = {f"{m}@{k}": [0, 0] for m in ("retr", "soundalike") for k in (4, 8)}
        hits_fix = {f"{m}@{k}": [0, 0] for m in ("retr", "soundalike") for k in (4, 8)}
        ms = []
        for t in test:
            if not t["said"]: continue
            ents = list(t["dictionary"])
            if mode == "big":  # the speaker's dictionary plus other held-out speakers' entries, like a long dictionary + screen names
                rest = [e for e in pool if e not in ents]; ents += rnd.sample(rest, min(len(rest), max(0, a.big - len(ents))))
            with torch.no_grad():  # entries are encoded once per dictionary in the app; time only the per-dictation part
                tv = model.enc.entries(torch.tensor(pad([enc_chars(e) for e in ents])))
                t0 = time.perf_counter()
                s = scores(torch, model, norm_tokens(t["input"]), ents, tv)
            ms.append((time.perf_counter() - t0) * 1000)
            rank = [ents[i] for i in sorted(range(len(ents)), key=lambda i: -s[i])]
            for k in (4, 8):
                sa = matches(ents, t["input"], k)
                for m, top in (("retr", rank[:k]), ("soundalike", sa)):
                    for e in t["said"]:
                        hits[f"{m}@{k}"][0] += e in top; hits[f"{m}@{k}"][1] += 1
                        if not re.search(r"(?<![\w])" + re.escape(e) + r"(?![\w])", t["input"]):  # this entity was misrecognized
                            hits_fix[f"{m}@{k}"][0] += e in top; hits_fix[f"{m}@{k}"][1] += 1
        res[mode] = dict(entries=len(t["dictionary"]) if mode == "dict" else a.big,
                         recall={k: round(v[0] / max(1, v[1]), 3) for k, v in hits.items()},
                         recall_misrecognized={k: round(v[0] / max(1, v[1]), 3) for k, v in hits_fix.items()},
                         n=next(iter(hits.values()))[1], n_misrecognized=next(iter(hits_fix.values()))[1], ms_mean_torch_1thread=round(sum(ms) / len(ms), 2),
                         ms_p90=round(sorted(ms)[int(len(ms) * 0.9)], 2))
    n_par = sum(p.numel() for p in model.parameters())
    res["params"] = n_par; res["fp32_mb"] = round(n_par * 4 / 1e6, 2)
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


def lists(a):
    """top-k candidates from each test speaker's whole dictionary -> {id: [terms]} for eval_vocab.py --mode retr"""
    import torch
    model = load(torch, a.model); out = {}
    with torch.no_grad():
        for t in map(json.loads, open(a.test)): out[t["id"]] = retrieve(torch, model, t["input"], t["dictionary"], a.k, a.min_score, a.margin)
    json.dump(out, open(a.out, "w"), indent=0, ensure_ascii=False); print("lists", len(out))


def export(a):
    """ONNX: chars (1, L) int64 -> per-character features (1, L, hid); plus the pooling projection as numpy (npz) so the app
    pools windows itself (max+mean over each window's characters, proj, normalize) and entries the same way."""
    import torch
    model = load(torch, a.model)

    class Feats(torch.nn.Module):
        def __init__(self, e): super().__init__(); self.e = e
        def forward(self, ids): return self.e.feats(ids)
    os.makedirs(a.out, exist_ok=True)
    torch.onnx.export(Feats(model.enc), torch.ones(1, 40, dtype=torch.long), os.path.join(a.out, "retriever_feats.onnx"),
                      input_names=["chars"], output_names=["feats"], dynamic_axes={"chars": {1: "L"}, "feats": {1: "L"}}, opset_version=17)
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    np.savez(os.path.join(a.out, "retriever_weights.npz"), **sd)
    print("exported", os.path.getsize(os.path.join(a.out, "retriever_feats.onnx")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--pairs"); ap.add_argument("--dicts"); ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--model"); ap.add_argument("--test"); ap.add_argument("--big", type=int, default=100)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=None)
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "export": export, "lists": lists}[a.cmd](a)


if __name__ == "__main__":
    main()
