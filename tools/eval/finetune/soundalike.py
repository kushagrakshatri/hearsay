"""Python port of the app's cleanup/SoundAlike.kt (matches + fix), used only as the baseline the app runs today
(respell sound-alikes after the model). isCommon = the app's assets/words/common-en.txt (SCOWL 10-35)."""
import os, re
WORD = re.compile(r"[\w']+", re.U)
_COMMON = None


def common():
    global _COMMON
    if _COMMON is None:
        p = os.environ.get("COMMON_WORDS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "app", "src",
                                                            "main", "assets", "words", "common-en.txt")
        _COMMON = {l.strip() for l in open(p) if l.strip()}
    return _COMMON


def is_common(w): return w.lower().replace("\u2019", "'") in common()
def norm(s): return "".join(c for c in s.lower() if c.isalnum())


def key(s):
    t = "".join(c for c in s.lower() if c.isalpha())
    if not t: return ""
    for a, b in (("ph", "f"), ("ck", "k"), ("sh", "x"), ("ch", "x"), ("gh", ""), ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k")):
        t = t.replace(a, b)
    t = re.sub(r"c(?=[eiy])", "s", t)
    if t.startswith("kn") or t.startswith("wr"): t = t[1:]
    out = []
    for i, ch in enumerate(t):
        m = {"c": "k", "k": "k", "q": "k", "g": "k", "z": "s", "s": "s", "v": "f", "f": "f", "d": "t", "t": "t", "b": "p", "p": "p",
             "m": "n", "n": "n", "j": "j"}.get(ch)
        if m is None:
            if ch in "aeiouyhw": m = "a" if i == 0 else None
            else: m = ch
        if m is None: continue
        if not out or out[-1] != m: out.append(m)
    return "".join(out)


def sounds_alike(x, y):
    if x == y: return True
    return any(x in g and y in g for g in ("ckqg", "sz", "fv", "bp", "dt", "gj", "aeiouy", "mn", "wv", "xs"))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[len(b)]


BIG = 1 << 31


def closeness(heard, target, tkey, keys):
    if heard == target: return 0
    if not sounds_alike(heard[0], target[0]): return BIG
    d = edit(heard, target)
    limit = 0 if len(target) <= 3 else 1 if len(target) <= 5 else max(1, int(len(target) * 0.3))
    if d <= limit: return d
    k = keys.setdefault(heard, key(heard))
    if len(tkey) >= 3 and len(heard) >= len(target) * 0.6 and len(heard) <= len(target) * 1.6 + 1 and k == tkey: return d + 1
    return BIG


def spelled_exactly(text, name):
    if not name: return False
    for m in re.finditer(re.escape(name), text):
        b = text[m.start() - 1] if m.start() > 0 else None; a = text[m.end()] if m.end() < len(text) else None
        if (b is None or not b.isalnum()) and (a is None or not a.isalnum()): return True
    return False


def matches(candidates, transcript, mx=5):
    if not candidates or not transcript.strip() or mx <= 0: return []
    words = WORD.findall(transcript)
    nw = [norm(w) for w in words]
    keys, scored = {}, []
    for name in dict.fromkeys(candidates):
        target = norm(name)
        if len(target) < 3 or spelled_exactly(transcript, name.strip()): continue
        nwords = len(name.split()); tkey = key(target); best = BIG
        for i in range(len(nw)):
            for span in range(1, min(nwords + 2, 4, len(nw) - i) + 1):
                heard = "".join(nw[i:i + span])
                if not heard: continue
                if len(heard) > len(target) * 2 + 2: break
                best = min(best, closeness(heard, target, tkey, keys))
        if best != BIG: scored.append((best, name.strip()))
    scored.sort(key=lambda x: x[0])
    return [n for _, n in scored[:mx]]


def fix(text, candidates, mx=5, isc=is_common):
    names = matches(candidates, text, mx)
    if not names: return text
    found = list(WORD.finditer(text)); nw = [norm(m.group()) for m in found]
    keys, hits = {}, []
    for name in names:
        target = norm(name); tkey = key(target); nwords = len(name.split()); best = None
        for i in range(len(nw)):
            for span in range(1, min(nwords + 2, 4, len(nw) - i) + 1):
                heard = "".join(nw[i:i + span])
                if not heard: continue
                if len(heard) > len(target) * 2 + 2: break
                sc = closeness(heard, target, tkey, keys)
                if sc == BIG: continue
                everyday = all(isc(m.group()) for m in found[i:i + span])
                if everyday and (sc > 0 or span == 1): continue
                if best is None or sc < best[3]: best = (found[i].start(), found[i + span - 1].end(), name, sc)
        if best: hits.append(best)
    kept = []
    for h in sorted(hits, key=lambda h: h[3]):
        if all(not (h[0] < k[1] and k[0] < h[1]) for k in kept): kept.append(h)
    for h in sorted(kept, key=lambda h: -h[0]): text = text[:h[0]] + h[2] + text[h[1]:]
    return text
