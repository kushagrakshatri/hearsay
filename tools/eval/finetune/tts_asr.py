#!/usr/bin/env python3
"""Step 1b (pod): speak each script with TTS and transcribe it with the app's Parakeet TDT 0.6B v2 (sherpa-onnx int8).

Like the app, speech is cut into pieces at pauses and each piece is transcribed on its own: every sentence is a piece,
and some sentences get an extra pause at a comma or mid-clause, so the ASR adds the stray periods/capitals the app sees
("two agents. continuously"). Same voice and rate for every piece of a script; light noise on some clips.

  tts_asr.py tts  --scripts scripts.jsonl --audio audio/ [--kokoro-frac 0.25]
  tts_asr.py asr  --scripts scripts.jsonl --audio audio/ --parakeet DIR --out asr.jsonl [--workers N]   (int8, CPU: the app's build)
  tts_asr.py asr-gpu --audio audio/ --parakeet FP32_DIR --out asr_gpu.jsonl --skip asr.jsonl  (fp32 export on CUDA, batched)
Output asr.jsonl: {id, ..., voice, pieces_spoken, pieces_asr, raw}
"""
import argparse, asyncio, json, os, random, re, subprocess, sys
import numpy as np

SR = 16000


def split_pieces(text, rnd):
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    out = []
    for s in sents:
        w = s.split()
        if len(w) >= 8 and rnd.random() < 0.3:
            commas = [i for i, x in enumerate(w[:-2]) if x.endswith(",") and i >= 2]
            cut = rnd.choice(commas) + 1 if commas and rnd.random() < 0.6 else rnd.randint(3, len(w) - 3)
            out += [" ".join(w[:cut]), " ".join(w[cut:])]
        else:
            out.append(s)
    # long run-ons: break at a comma roughly every 25 words
    final = []
    for p in out:
        w = p.split()
        while len(w) > 30:
            commas = [i for i, x in enumerate(w[10:30], 10) if x.endswith(",")]
            cut = (commas[-1] + 1) if commas else 25
            final.append(" ".join(w[:cut])); w = w[cut:]
        if w: final.append(" ".join(w))
    return final


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


async def edge_one(sem, text, voice, rate, path):
    import edge_tts
    async with sem:
        for attempt in range(4):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(path)
                if os.path.getsize(path) > 1000: return True
            except Exception:
                await asyncio.sleep(1 + attempt * 2)
    return False


async def edge_all(tasks, conc):
    sem = asyncio.Semaphore(conc)
    res = await asyncio.gather(*[edge_one(sem, *t) for t in tasks])
    return sum(res)


async def edge_voices():
    import edge_tts
    vs = await edge_tts.list_voices()
    return [v["ShortName"] for v in vs if v["Locale"].startswith("en-")]


FALLBACK_VOICES = ["en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural",
                   "en-US-ChristopherNeural", "en-GB-RyanNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural", "en-AU-WilliamNeural"]
KOKORO = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_aoede", "af_kore", "am_adam", "am_michael", "am_fenrir",
          "am_puck", "am_echo", "bf_emma", "bf_isabella", "bm_george", "bm_fable", "bm_lewis"]


def cmd_tts(a):
    rnd = random.Random(11)
    items = [json.loads(l) for l in open(a.scripts)]
    os.makedirs(a.audio, exist_ok=True)
    try: voices = asyncio.run(edge_voices())
    except Exception: voices = FALLBACK_VOICES
    indian = [v for v in voices if v.startswith("en-IN")]
    us = [v for v in voices if v.startswith("en-US")]
    other = [v for v in voices if v not in indian and v not in us]
    plan, edge_tasks, kok = [], [], []
    for it in items:
        pieces = split_pieces(it["spoken"], rnd)
        eng = "kokoro" if rnd.random() < a.kokoro_frac else "edge"
        if eng == "edge":
            r = rnd.random(); voice = rnd.choice(indian if r < 0.3 else us if r < 0.75 else other)
            rate = f"{rnd.choice([-15, -10, -5, 0, 0, 5, 10, 15, 20, 25]):+d}%"
        else:
            voice = rnd.choice(KOKORO); rate = rnd.choice([0.85, 0.95, 1.0, 1.0, 1.1, 1.2])
        it.update(engine=eng, voice=voice, rate=rate, pieces_spoken=pieces, noise=rnd.random() < 0.3)
        for j, p in enumerate(pieces):
            path = os.path.join(a.audio, f"{it['id']}_{j}.mp3" if eng == "edge" else f"{it['id']}_{j}.wav")
            if os.path.exists(path) and os.path.getsize(path) > 1000: continue
            (edge_tasks if eng == "edge" else kok).append((p, voice, rate, path))
        plan.append(it)
    json.dump(plan, open(os.path.join(a.audio, "plan.json"), "w"))
    print("edge clips", len(edge_tasks), "kokoro clips", len(kok), flush=True)
    import threading
    res = {}
    th = threading.Thread(target=lambda: res.update(ok=asyncio.run(edge_all(edge_tasks, a.conc)) if edge_tasks else 0))
    th.start()  # edge-tts is network-bound: run it while Kokoro uses the GPU
    if kok:
        import soundfile as sf
        from kokoro import KPipeline
        pipes = {"a": KPipeline(lang_code="a"), "b": KPipeline(lang_code="b")}
        for i, (p, v, r, path) in enumerate(kok):
            try:
                aud = [x.audio.cpu().numpy() if hasattr(x.audio, "cpu") else x.audio for x in pipes[v[0]](p, voice=v, speed=r)]
                sf.write(path, np.concatenate(aud), 24000)
            except Exception as e:
                print("kokoro fail", path, e, flush=True)
            if i % 500 == 0: print("kokoro", i, flush=True)
    th.join(); ok = res.get("ok", 0)
    print("edge ok", ok, "/", len(edge_tasks), flush=True)


_rec = None
def _init(pk):
    global _rec
    import sherpa_onnx
    _rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{pk}/encoder.int8.onnx", decoder=f"{pk}/decoder.int8.onnx",
        joiner=f"{pk}/joiner.int8.onnx", tokens=f"{pk}/tokens.txt", model_type="nemo_transducer", num_threads=1)


def _asr(job):
    it, audio_dir = job
    rnd = random.Random(it["id"])
    outs = []
    for j in range(len(it["pieces_spoken"])):
        path = os.path.join(audio_dir, f"{it['id']}_{j}." + ("mp3" if it["engine"] == "edge" else "wav"))
        if not os.path.exists(path): return None
        x = decode(path)
        if len(x) < 1600: return None
        if it["noise"]:
            snr = rnd.uniform(12, 30); p = float(np.mean(x ** 2)) + 1e-9
            x = x + np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x)).astype(np.float32)
        sil = np.zeros(int(0.25 * SR), dtype=np.float32)
        s = _rec.create_stream(); s.accept_waveform(SR, np.concatenate([sil, x, sil])); _rec.decode_stream(s)
        outs.append(s.result.text.strip())
    it = dict(it); it["pieces_asr"] = outs; it["raw"] = " ".join(o for o in outs if o)
    return it


def cmd_asr_gpu(a):
    """Same pieces through the fp32 Parakeet export on CUDA, batched (int8 on the pod's 8 vCPUs ran ~1 h per 1000 scripts).
    fp32 makes slightly fewer recognition errors than the app's int8 build; items already done on CPU are skipped."""
    import sherpa_onnx
    from concurrent.futures import ThreadPoolExecutor
    pk = a.parakeet
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{pk}/encoder.onnx", decoder=f"{pk}/decoder.onnx",
        joiner=f"{pk}/joiner.onnx", tokens=f"{pk}/tokens.txt", model_type="nemo_transducer", num_threads=2, provider="cuda")
    plan = json.load(open(os.path.join(a.audio, "plan.json")))
    done = {json.loads(l)["id"] for p in a.skip for l in open(p)}
    plan = [it for it in plan if it["id"] not in done]
    pool = ThreadPoolExecutor(8)
    def load(it):
        rnd = random.Random(it["id"]); xs = []
        for j in range(len(it["pieces_spoken"])):
            path = os.path.join(a.audio, f"{it['id']}_{j}." + ("mp3" if it["engine"] == "edge" else "wav"))
            if not os.path.exists(path): return None
            x = decode(path)
            if len(x) < 1600: return None
            if it["noise"]:
                snr = rnd.uniform(12, 30); p = float(np.mean(x ** 2)) + 1e-9
                x = x + np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x)).astype(np.float32)
            xs.append(np.concatenate([np.zeros(4000, np.float32), x, np.zeros(4000, np.float32)]))
        return xs
    n = 0
    with open(a.out, "w") as f:
        for b in range(0, len(plan), a.batch):
            items = plan[b:b + a.batch]
            auds = list(pool.map(load, items))
            streams = []
            for it, xs in zip(items, auds):
                if xs is None: continue
                for x in xs:
                    s = rec.create_stream(); s.accept_waveform(SR, x); streams.append((it["id"], s))
            try:
                rec.decode_streams([s for _, s in streams])
            except RuntimeError:  # CUDA arena out of memory on a long batch: redo it one piece at a time
                streams = []
                for it, xs in zip(items, auds):
                    for x in xs or []:
                        s = rec.create_stream(); s.accept_waveform(SR, x); rec.decode_stream(s); streams.append((it["id"], s))
            k = 0
            for it, xs in zip(items, auds):
                if xs is None: continue
                outs = [streams[k + j][1].result.text.strip() for j in range(len(xs))]; k += len(xs)
                r = dict(it, pieces_asr=outs, raw=" ".join(o for o in outs if o), asr="fp32-cuda")
                if r["raw"]: f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
            f.flush(); print("asr-gpu", n, flush=True)
    print("asr-gpu done", n)


def cmd_asr(a):
    from multiprocessing import Pool
    plan = json.load(open(os.path.join(a.audio, "plan.json")))
    n = 0
    with Pool(a.workers, initializer=_init, initargs=(a.parakeet,)) as pool, open(a.out, "w") as f:
        for r in pool.imap_unordered(_asr, [(it, a.audio) for it in plan], chunksize=4):
            if r and r["raw"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
                if n % 500 == 0: print("asr", n, flush=True)
    print("asr done", n, "/", len(plan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--scripts"); ap.add_argument("--audio", default="audio")
    ap.add_argument("--kokoro-frac", type=float, default=0.25); ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--parakeet"); ap.add_argument("--out", default="asr.jsonl"); ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--skip", nargs="*", default=[]); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    {"tts": cmd_tts, "asr": cmd_asr, "asr-gpu": cmd_asr_gpu}[a.cmd](a)


if __name__ == "__main__":
    main()
