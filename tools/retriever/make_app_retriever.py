#!/usr/bin/env python3
"""Packs the names retriever (fine-tune run 3/4's char-CNN, tools/eval/finetune/retriever.py on ft/qwen3-cleanup) for the app,
and writes the parity vectors the app's unit test checks NameRetriever against.

  make_app_retriever.py --ft-dir <ft worktree>/tools/eval/finetune --model work/ft/retr2/retriever.pt \
      --onnx work/ft/retr2/retriever_feats.onnx --test-names work/ft/v3/test_names.jsonl \
      --run4-lists work/ft/v4/retr_lists_k4t45.json --app app/src

Writes
  app/src/main/assets/retriever/names_retriever_v1.bin   the weights, raw float32 little-endian (format below)
  app/src/test/resources/retriever_parity.tsv            transcripts, pools, torch's score for every entry, the gated list
and checks, before writing anything:
  1. ONNX Runtime's per-character features (the exported retriever_feats.onnx) == this file's numpy forward pass (same weights),
  2. this numpy pass's scores == retriever.py's torch scores on all 442 names-test items,
  3. this numpy pass's gated lists (top 4, score >= 0.45) == the lists run 4 was evaluated with (v4/retr_lists_k4t45.json).
The app runs the same math in plain Kotlin (cleanup/NameRetriever.kt): 178k parameters, no runtime needed.

Weights file: b"HSNR", int32 version (1), int32 tensor count, then per tensor: int32 ndim, int32 dims..., float32 data (C order),
in this order: emb (44,32), c1.w (128,32,3), c1.b, c2.w (128,128,3), c2.b, c3.w (128,128,5), c3.b, proj.w (128,256), proj.b.
"""
import argparse, json, os, struct, sys
import numpy as np

ORDER = ["enc.emb.weight", "enc.c1.weight", "enc.c1.bias", "enc.c2.weight", "enc.c2.bias", "enc.c3.weight", "enc.c3.bias",
         "enc.proj.weight", "enc.proj.bias"]
K, MIN_SCORE = 4, 0.45


def conv(x, w, b):  # x (C, L), w (O, C, k), zero padding k//2 -> (O, L)
    k = w.shape[2]; p = k // 2; L = x.shape[1]
    xp = np.pad(x, ((0, 0), (p, p)))
    out = np.tile(b[:, None], (1, L)).astype(np.float64)
    for j in range(k): out += w[:, :, j].astype(np.float64) @ xp[:, j:j + L]
    return out.astype(np.float32)


def feats(W, ids):  # ids list of int (no padding) -> (L, hid)
    x = W["enc.emb.weight"][np.array(ids)].T
    r = lambda v: np.maximum(v, 0)
    x = r(conv(x, W["enc.c1.weight"], W["enc.c1.bias"]))
    x = x + r(conv(x, W["enc.c2.weight"], W["enc.c2.bias"]))
    x = x + r(conv(x, W["enc.c3.weight"], W["enc.c3.bias"]))
    return x.T


def pool(W, f):  # f (n, hid) -> unit (dim,)
    v = np.concatenate([f.max(0), f.mean(0)])
    y = W["enc.proj.weight"].astype(np.float64) @ v + W["enc.proj.bias"]
    return (y / max(np.linalg.norm(y), 1e-12)).astype(np.float32)


def np_scores(RT, W, transcript, entries):
    toks = RT.norm_tokens(transcript)
    if not toks: return [0.0] * len(entries)
    text, offs = RT.ctx_layout(toks)
    f = feats(W, RT.enc_chars(text))
    wv = np.stack([pool(W, f[offs[i][0]:offs[j - 1][1]]) for i, j in RT.win_list(len(toks))])
    ev = np.stack([pool(W, feats(W, RT.enc_chars(e))) for e in entries])
    return (wv @ ev.T).max(0).tolist()


def gated(entries, s):
    ranked = sorted(zip(entries, s), key=lambda x: -x[1])
    return [e for e, x in ranked[:K] if x >= MIN_SCORE]


EDGE = [  # transcript, extra pool entries (hand-written edge cases: punctuation, curly apostrophes, digits, unicode, empty)
    ("", ["Kushagra"]),
    ("ok", ["Okta", "OK Go"]),
    ("Hey cash agra, can you ping mug the about the run pod invoice?", ["Kushagra", "Mugdha", "RunPod", "Hearsay", "F5", "Kshatri"]),
    ("I\u2019m meeting Jose at the cafe on 5th & Main, then calling Zoë.", ["José", "Zoë", "5th & Main", "Joe's", "C++", "AT&T"]),
    ("the k latency dashboard in velo sync core is down again\u00a0since nine", ["K-Latency", "VeloSync-Core", "VeloSync", "Nine.io"]),
    ("Send it to doctor o'brien and mister smith-jones by 3 30 pm", ["Dr. O'Brien", "Smith-Jones", "O\u2019Brien", "3:30"]),
    ("we shipped hearsay to the play store\tand f droid today", ["Hearsay", "F-Droid", "Play Store", "😀 Emoji Name", "Ünïcödé"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-dir", required=True); ap.add_argument("--model", required=True); ap.add_argument("--onnx", required=True)
    ap.add_argument("--test-names", required=True); ap.add_argument("--run4-lists", required=True); ap.add_argument("--app", required=True)
    ap.add_argument("--cases", type=int, default=14)
    a = ap.parse_args()
    sys.path.insert(0, a.ft_dir)
    import torch, onnxruntime as ort
    import retriever as RT
    torch.set_num_threads(2)
    model = RT.load(torch, a.model)
    W = {k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()}

    # 1. ONNX Runtime features == numpy features
    sess = ort.InferenceSession(a.onnx)
    for t in ["hey cash agra can you ping mugdha", "a", "velo sync core k latency " * 8]:
        ids = RT.enc_chars(t)
        o = sess.run(None, {"chars": np.array([ids], dtype=np.int64)})[0][0]
        d = np.abs(o - feats(W, ids)).max()
        assert d < 1e-4, ("onnx vs numpy feats", t, d)
    print("onnx feats == numpy feats (max abs diff < 1e-4)")

    # 2. + 3. numpy scores == torch scores; gated lists == run 4's eval lists
    test = [json.loads(l) for l in open(a.test_names)]
    lists = json.load(open(a.run4_lists))
    worst = 0.0; mism = 0
    with torch.no_grad():
        for t in test:
            ts = RT.scores(torch, model, RT.norm_tokens(t["input"]), t["dictionary"])
            ns = np_scores(RT, W, t["input"], t["dictionary"])
            worst = max(worst, max(abs(x - y) for x, y in zip(ts, ns)))
            if gated(t["dictionary"], ns) != lists[t["id"]]: mism += 1
    print(f"numpy vs torch scores on {len(test)} items: max abs diff {worst:.2e}; gated lists differing from run 4's: {mism}")
    assert worst < 1e-4 and mism == 0

    # weights
    out = os.path.join(a.app, "main", "assets", "retriever", "names_retriever_v1.bin")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"HSNR"); f.write(struct.pack("<ii", 1, len(ORDER)))
        for k in ORDER:
            v = np.ascontiguousarray(W[k], dtype="<f4")
            f.write(struct.pack("<i", v.ndim)); f.write(struct.pack(f"<{v.ndim}i", *v.shape)); f.write(v.tobytes())
    print("wrote", out, os.path.getsize(out))

    # parity vectors: names-test items (pool = speaker dictionary + other speakers' entries, like dictionary + screen names) + edge cases
    rnd = np.random.default_rng(7)
    allents = sorted({e for t in test for e in t["dictionary"]})
    picks = [test[i] for i in rnd.choice(len(test), a.cases, replace=False)]
    cases = []
    for t in picks:
        rest = [e for e in allents if e not in t["dictionary"]]
        cases.append((t["input"], list(t["dictionary"]) + [rest[i] for i in rnd.choice(len(rest), 16, replace=False)]))
    for tr, extra in EDGE:
        cases.append((tr, extra + [allents[i] for i in rnd.choice(len(allents), 6, replace=False)]))
    tsv = os.path.join(a.app, "test", "resources", "retriever_parity.tsv")
    os.makedirs(os.path.dirname(tsv), exist_ok=True)
    near = 0
    with open(tsv, "w", encoding="utf-8") as f, torch.no_grad():
        f.write("# Generated by tools/retriever/make_app_retriever.py from retriever.py (torch). T transcript, E entry + score,"
                " G the gated list (top 4, score >= 0.45), ';'-joined. Tabs and newlines in transcripts are written as \\t / \\n.\n")
        for tr, ents in cases:
            s = RT.scores(torch, model, RT.norm_tokens(tr), ents)
            near += sum(abs(x - MIN_SCORE) < 1e-3 for x in s)
            f.write("T\t" + tr.replace("\t", "\\t").replace("\n", "\\n") + "\n")
            for e, x in zip(ents, s): f.write(f"E\t{e}\t{x:.7f}\n")
            g = RT.gate(sorted(zip(ents, s), key=lambda x: -x[1]), K, MIN_SCORE)
            f.write("G\t" + ";".join(g) + "\n")
    print("wrote", tsv, len(cases), "cases; scores within 1e-3 of the threshold:", near)


if __name__ == "__main__":
    main()
