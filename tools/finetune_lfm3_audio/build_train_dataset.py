#!/usr/bin/env python3
"""Production audio-to-clean-text training dataset builder for LFM3-Audio-2B LoRA.

Builds up to ~10,000 zero-noise audio -> clean-text training rows:
  - ~35% real human spontaneous/accented speech (AMI ihm + Common Voice Indian/general)
    with deterministic filler stripping + strict meaning/negation preservation gates.
  - ~50% diverse 8-voice edge_tts synthetic cleanup pairs covering fillers, retroactive
    self-corrections/restarts, spoken numbers/digits, dictionary & on-screen name biasing
    with negative distractors, casual vs polished style, and no-chat questions/imperatives.
  - ~15% verbatim ASR anchor rows ("Perform ASR in English.") on real human audio so
    acoustic hearing never regresses.

Supports fast local smoke testing (`--sample 20` or `--dry-run`) without downloading
multi-GB datasets onto the Mac mini, and full 10k generation on RunPod (`--real-source hf`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prompts  # noqa: E402

DEFAULT_EVAL_MANIFEST = SCRIPT_DIR / "eval_data/manifest.jsonl"
DEFAULT_SHOOTOUT_JSON = Path("/Users/kushagrakshatri/hearsay-shootout/parakeet_results.json")
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

TRAIN_VOICES = [
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
    "en-US-AndrewNeural",
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
]

NEGATION_WORDS = {
    "no",
    "not",
    "never",
    "none",
    "nothing",
    "neither",
    "nor",
    "without",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "can't",
    "cannot",
    "haven't",
    "hasn't",
    "hadn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "shouldn't",
    "wouldn't",
    "couldn't",
    "mustn't",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "so", "if", "then", "that", "this",
    "to", "of", "in", "on", "at", "for", "with", "from", "by", "as", "is",
    "am", "are", "was", "were", "be", "been", "being", "it", "its", "i",
    "you", "we", "they", "he", "she", "my", "your", "our", "their", "just",
    "well", "yeah", "okay", "ok", "oh", "um", "uh", "uhm", "er", "erm", "hmm",
    "like", "basically", "actually", "literally", "sort", "kind", "mean", "know",
}

# Filler patterns removed deterministically from real spontaneous speech (AMI).
_FILLER_RE = re.compile(
    r"(?:(?<=\s)|^)(?:um+|uh+|uhm+|er+|erm+|hmm+|mm-hmm|mmhmm|you know|i mean|sort of|kind of)(?:(?=\s|[,.!?])|$)",
    re.I,
)
_STUTTER_RE = re.compile(r"\b(\w+)(\s+\1\b)+", re.I)


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_words(s: str) -> list[str]:
    t = norm_text(s)
    return t.split() if t else []


def content_words(s: str) -> set[str]:
    return {w for w in norm_words(s) if w not in STOPWORDS and len(w) >= 3}


def negations_in(s: str) -> set[str]:
    return {w for w in norm_words(s) if w in NEGATION_WORDS}


def deterministic_clean_spontaneous(raw_ref: str, style: str = "POLISHED") -> str:
    """Deterministically cleans spontaneous AMI/human transcripts without inventing content."""
    s = raw_ref.strip()
    # AMI transcripts are often ALL CAPS
    if s.isupper():
        s = s.lower()
    s = _FILLER_RE.sub(" ", s)
    s = _STUTTER_RE.sub(r"\1", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([,.;:!?]){2,}", r"\1", s)
    s = re.sub(r"^\s*[,;:]\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    # Capitalize first letter and standalone 'i' / contractions
    s = s[0].upper() + s[1:]
    s = re.sub(r"\bi(?='(?:m|ve|ll|d)\b|\b)", "I", s)
    if s[-1] not in ".!?":
        s = s + "."
    return prompts.post_process(s, style)


def passes_meaning_preservation(raw_text: str, clean_text: str) -> tuple[bool, str]:
    """Strict gate ensuring deterministic cleaning never drops meaning words or negations."""
    raw_w = norm_words(raw_text)
    clean_w = norm_words(clean_text)
    if len(clean_w) < 2:
        return False, "too_short"
    if len(clean_w) < len(raw_w) * 0.45:
        return False, "excessive_drop"
    raw_neg = negations_in(raw_text)
    clean_neg = negations_in(clean_text)
    if not raw_neg.issubset(clean_neg):
        return False, f"dropped_negation:{sorted(raw_neg - clean_neg)}"
    raw_c = content_words(raw_text)
    clean_c = content_words(clean_text)
    if raw_c:
        retained = len(raw_c & clean_c) / len(raw_c)
        if retained < 0.85:
            return False, f"low_content_retention:{retained:.2f}"
    return True, "ok"


class EvalOverlapGuard:
    """Guarantees zero overlap with eval_data/manifest.jsonl (text or audio)."""

    def __init__(self, eval_manifest: Path | None) -> None:
        self.eval_texts: set[str] = set()
        self.eval_word_sets: list[set[str]] = []
        self.eval_audio_paths: set[str] = set()
        self.eval_audio_names: set[str] = set()
        if eval_manifest and eval_manifest.exists():
            for line in eval_manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                for field in ("target", "spoken"):
                    val = rec.get(field)
                    if val:
                        nt = norm_text(val)
                        self.eval_texts.add(nt)
                        ws = set(nt.split())
                        if len(ws) >= 4:
                            self.eval_word_sets.append(ws)
                wav = rec.get("wav")
                if wav:
                    p = Path(wav)
                    self.eval_audio_paths.add(str(p.resolve()))
                    self.eval_audio_names.add(p.name)

    def overlaps_audio(self, path: str | Path) -> bool:
        p = Path(path)
        return str(p.resolve()) in self.eval_audio_paths or p.name in self.eval_audio_names

    def overlaps_text(self, text: str) -> bool:
        nt = norm_text(text)
        if nt in self.eval_texts:
            return True
        ws = set(nt.split())
        if len(ws) >= 4:
            for ews in self.eval_word_sets:
                union = len(ws | ews)
                if union and (len(ws & ews) / union) >= 0.85:
                    return True
        return False


# -----------------------------------------------------------------------------
# Combinatorial synthetic prompt-pair generators (zero overlap with eval suite)
# -----------------------------------------------------------------------------

_PEOPLE = [
    "Rohan", "Priya", "Vikram", "Neha", "Arjun", "Kavya", "Devika", "Nikhil",
    "Sanya", "Karthik", "Meera", "Aarav", "Ishaan", "Tanvi", "Ritu", "Sameer",
    "Daniel", "Rachel", "Hannah", "Lucas", "Claire", "Nathan", "Sophia", "Ben",
    "Elena", "Marcus", "Olivia", "Trevor", "Natalie", "Owen",
]

_TECH_TERMS = [
    "GraphQL", "FastAPI", "Tailscale", "Cloudflare", "PostHog", "Sentry",
    "Gradle", "RunPod", "HuggingFace", "Raycast", "Linear", "Notion",
    "Supabase", "Vercel", "Figma", "Stripe", "TestFlight", "PlayConsole",
    "Whisper", "Deepgram", "Obsidian", "Slack", "Jira", "Confluence",
    "Docker", "SQLite", "DuckDB", "Redis", "Prometheus", "Grafana",
]

_CITIES = [
    "Fremont", "Sunnyvale", "Cupertino", "Milpitas", "Dublin", "Livermore",
    "Palo Alto", "Mountain View", "Oakland", "Seattle", "Bengaluru", "Pune",
    "Hyderabad", "Mumbai", "Chicago", "Boston", "Denver", "Portland",
]

_DISTRACTORS = [
    "Kochi", "Jaipur", "Subramanian", "Nagarjuna", "ClickHouse", "ArgoCD",
    "Kinesis", "Airflow", "Srinivas", "Prashanth", "Varanasi", "Nagpur",
    "Kafka", "Envoy", "Istio", "Pulumi", "Celery", "Milvus", "Qdrant",
    "LangGraph", "Bharath", "Deepika", "Gaurav", "Harshita",
]

_FILLER_CLAUSES = [
    ("I wanted to follow up on the {topic}", "and see if we can wrap it up before {day}"),
    ("We should double check the {topic}", "before pushing the update to {env}"),
    ("Can you take a quick look at the {topic}", "because it didn't pass the smoke test yesterday"),
    ("Let's hold off on changing the {topic}", "until {person} reviews the latency numbers"),
    ("I noticed the {topic} is still flaking", "so we shouldn't ship it without a retry guard"),
    ("Could you share the notes from the {topic}", "so everyone stays aligned on next steps"),
    ("We probably need another hour for the {topic}", "since the database migration took longer than expected"),
    ("Remember not to overwrite the {topic}", "while we're benchmarking the new checkpoint"),
    ("I'm heading out to {city} right after lunch", "so ping me if anything breaks in {env}"),
    ("Let's keep the {topic} simple for now", "and avoid adding extra dependencies before Friday"),
]

_TOPICS = [
    "checkout flow", "billing webhook", "audio pipeline", "sync service",
    "crash dashboard", "search index", "login screen", "export script",
    "design spec", "deployment checklist", "metrics table", "cache layer",
    "notification worker", "voice trigger", "API gateway", "backup job",
]

_ENVS = ["staging", "production", "beta", "internal testing", "canary"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

_NO_CHAT_TEMPLATES = [
    "Can you draft a short status update about the {topic} for {person}?",
    "What is the fastest train from {city} to the airport on {day}?",
    "Write a polite reminder to {person} about reviewing the {topic}.",
    "Summarize the pros and cons of moving our {topic} to {tech}.",
    "How do I profile memory allocations for a {tech} service?",
    "List three team dinner spots near {city} with vegetarian options.",
    "Explain why {tech} caches break when query headers change.",
    "Turn these bullet points into a crisp release note for {env}.",
    "Should we use {tech} or {tech2} for our {topic}?",
    "Help me outline a five-minute demo of the {topic} for {day}.",
]


def _pick_disjoint_distractors(rng: random.Random, used_text: str, count: int) -> list[str]:
    low = used_text.lower()
    pool = [d for d in _DISTRACTORS if d.lower() not in low]
    rng.shuffle(pool)
    return pool[:count]


def make_synthetic_specs(
    count: int,
    seed: int,
    overlap_guard: EvalOverlapGuard,
) -> list[dict[str, Any]]:
    """Generates `count` diverse, zero-noise synthetic cleanup pairs."""
    rng = random.Random(seed)
    categories = [
        "fillers",
        "restarts",
        "numbers_digits",
        "names_dict",
        "casual_vs_polished",
        "no_chat_guard",
    ]
    weights = [0.22, 0.20, 0.16, 0.20, 0.12, 0.10]

    specs: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    attempts = 0
    max_attempts = max(count * 25, 500)

    while len(specs) < count and attempts < max_attempts:
        attempts += 1
        cat = categories[len(specs)] if len(specs) < len(categories) else rng.choices(categories, weights=weights, k=1)[0]
        voice = TRAIN_VOICES[len(specs) % len(TRAIN_VOICES)]
        style = rng.choice(["POLISHED", "CASUAL"])

        person = rng.choice(_PEOPLE)
        person2 = rng.choice([p for p in _PEOPLE if p != person])
        tech = rng.choice(_TECH_TERMS)
        tech2 = rng.choice([t for t in _TECH_TERMS if t != tech])
        city = rng.choice(_CITIES)
        city2 = rng.choice([c for c in _CITIES if c != city])
        topic = rng.choice(_TOPICS)
        env = rng.choice(_ENVS)
        day1 = rng.choice(_DAYS)
        day2 = rng.choice([d for d in _DAYS if d != day1])

        dictionary: list[str] = []
        screen_names: list[str] = []
        must_remove: list[str] = []
        must_keep: list[str] = []
        distractors: list[str] = []

        if cat == "fillers":
            a, b = rng.choice(_FILLER_CLAUSES)
            p1 = a.format(topic=topic, env=env, day=day1, person=person, city=city)
            p2 = b.format(topic=topic, env=env, day=day1, person=person, city=city)
            filler1 = rng.choice(["um", "uh", "uhm", "you know", "like", "I mean", "sort of"])
            filler2 = rng.choice(["um", "uh", "you know", "like"])
            if rng.random() < 0.5:
                spoken = f"{p1}, {filler1}, {p2}."
                must_remove = [filler1]
            else:
                spoken = f"{filler1.capitalize()}, {p1[0].lower()}{p1[1:]}, {filler2}, {p2}."
                must_remove = [filler1, filler2]
            target = prompts.post_process(f"{p1} {p2}.", style)
            if person in target:
                screen_names = [person]
            must_keep = [w for w in [person, city, topic.split()[0]] if w.lower() in target.lower()]

        elif cat == "restarts":
            variant = rng.randint(0, 4)
            marker = rng.choice(["actually no", "wait no", "sorry", "I mean", "scratch that", "no wait"])
            if variant == 0:
                h1, h2 = rng.choice([(2, 4), (3, 5), (9, 11), (10, 1)])
                m2 = rng.choice(["00", "15", "30", "45"])
                t2 = f"{h2}:{m2}"
                spoken = f"Let's move the standup to {day1} at {h1}, {marker}, make it {day2} at {t2}."
                target = prompts.post_process(f"Let's move the standup to {day2} at {t2}.", style)
                must_remove = [day1, marker]
                must_keep = [day2, t2]
            elif variant == 1:
                spoken = f"Assign the {topic} ticket to {person}, {marker}, {person2}, before lunch."
                target = prompts.post_process(f"Assign the {topic} ticket to {person2} before lunch.", style)
                screen_names = [person, person2]
                must_remove = [person, marker]
                must_keep = [person2, "ticket"]
            elif variant == 2:
                spoken = f"We should deploy on {tech}, {marker}, let's keep it on {tech2} for now."
                target = prompts.post_process(f"Let's keep it on {tech2} for now.", style)
                dictionary = [tech, tech2]
                must_remove = [tech, marker]
                must_keep = [tech2]
            elif variant == 3:
                amt1 = rng.choice([120, 250, 400, 600])
                amt2 = amt1 + rng.choice([50, 75, 150, 200])
                spoken = f"Cap the monthly spend at {amt1} dollars, {marker}, make that {amt2} dollars."
                target = prompts.post_process(f"Cap the monthly spend at ${amt2}.", style)
                must_remove = [str(amt1), marker]
                must_keep = [str(amt2), "spend"]
            else:
                spoken = f"Book the offsite in {city}, {marker}, let's do {city2} instead."
                target = prompts.post_process(f"Let's do the offsite in {city2} instead.", style)
                dictionary = [city, city2]
                must_remove = [city, marker]
                must_keep = [city2, "instead"]

        elif cat == "numbers_digits":
            variant = rng.randint(0, 4)
            if variant == 0:
                num_pairs = [
                    ("two oh eight", "208"), ("three fourteen", "314"),
                    ("four oh five", "405"), ("five twenty two", "522"),
                    ("one eighty seven", "187"), ("six forty nine", "649"),
                ]
                sp_num, dg_num = rng.choice(num_pairs)
                spoken = f"Verify build {sp_num} before tagging {env}."
                target = prompts.post_process(f"Verify build {dg_num} before tagging {env}.", style)
                must_keep = ["build", dg_num]
            elif variant == 1:
                time_pairs = [
                    ("eight fifteen AM", "8:15 AM"), ("nine forty five AM", "9:45 AM"),
                    ("two thirty PM", "2:30 PM"), ("six fifteen PM", "6:15 PM"),
                    ("eleven thirty AM", "11:30 AM"),
                ]
                sp_t, dg_t = rng.choice(time_pairs)
                spoken = f"Can we sync with {person} at {sp_t} on {day1}?"
                target = f"Can we sync with {person} at {dg_t} on {day1}?"
                screen_names = [person]
                must_keep = [person, dg_t]
            elif variant == 2:
                price_pairs = [
                    ("eighteen dollars and seventy five cents", "$18.75"),
                    ("thirty four dollars and twenty cents", "$34.20"),
                    ("sixty five dollars and fifty cents", "$65.50"),
                    ("ninety nine dollars and ninety five cents", "$99.95"),
                ]
                sp_p, dg_p = rng.choice(price_pairs)
                spoken = f"Expense {sp_p} for the team lunch in {city}."
                target = prompts.post_process(f"Expense {dg_p} for the team lunch in {city}.", style)
                must_keep = [dg_p.lstrip("$"), city]
            elif variant == 3:
                room_pairs = [
                    ("four dash two one nine", "4-219"),
                    ("three dash six zero five", "3-605"),
                    ("seven dash one four two", "7-142"),
                    ("five dash eight three zero", "5-830"),
                ]
                sp_r, dg_r = rng.choice(room_pairs)
                spoken = f"We moved the interview to conference room {sp_r}."
                target = prompts.post_process(f"We moved the interview to conference room {dg_r}.", style)
                must_keep = ["room", dg_r]
            else:
                pct_pairs = [
                    ("ninety four percent", "94%"),
                    ("seventy eight percent", "78%"),
                    ("thirty five percent", "35%"),
                    ("sixty two percent", "62%"),
                ]
                sp_pct, dg_pct = rng.choice(pct_pairs)
                spoken = f"Cache hit rate climbed to {sp_pct} after the {tech} tweak."
                target = prompts.post_process(f"Cache hit rate climbed to {dg_pct} after the {tech} tweak.", style)
                dictionary = [tech]
                must_keep = [dg_pct, tech]

        elif cat == "names_dict":
            filler = rng.choice(["um", "uh", ""])
            mid = f", {filler}, " if filler else " "
            spoken = (
                f"Ask {person} to check {tech} and {tech2}{mid}"
                f"before the {city} launch on {day1}."
            )
            target = prompts.post_process(
                f"Ask {person} to check {tech} and {tech2} before the {city} launch on {day1}.",
                style,
            )
            distractors = _pick_disjoint_distractors(rng, target, count=6)
            dictionary = [tech, tech2] + distractors[:3]
            screen_names = [person, city] + distractors[3:]
            rng.shuffle(dictionary)
            rng.shuffle(screen_names)
            must_remove = [filler] if filler else []
            must_keep = [person, tech, tech2, city]

        elif cat == "casual_vs_polished":
            style = "CASUAL" if (len(specs) % 2 == 0) else "POLISHED"
            if style == "CASUAL":
                spoken = f"Hey {person}, um, running ten minutes late to {city}, grab coffee without me."
                target = prompts.post_process(
                    f"Hey {person}, running 10 minutes late to {city}, grab coffee without me.",
                    "CASUAL",
                )
                must_remove = ["um"]
                must_keep = [person, "10", city, "without"]
            else:
                spoken = (
                    f"Please confirm with {person} that the {topic} is ready in {env}, "
                    f"uh, and send the sign-off by {day1}."
                )
                target = (
                    f"Please confirm with {person} that the {topic} is ready in {env}, "
                    f"and send the sign-off by {day1}."
                )
                must_remove = ["uh"]
                must_keep = [person, env, day1]
            screen_names = [person]

        else:  # no_chat_guard
            style = "POLISHED"
            tpl = rng.choice(_NO_CHAT_TEMPLATES)
            spoken = tpl.format(
                topic=topic, person=person, city=city, day=day1, tech=tech, tech2=tech2, env=env
            )
            target = spoken
            if tech in target:
                dictionary.append(tech)
            if tech2 in target:
                dictionary.append(tech2)
            if person in target:
                screen_names.append(person)
            must_keep = [w for w in [person, tech, city] if w.lower() in target.lower()]

        nt = norm_text(target)
        if nt in seen_targets or overlap_guard.overlaps_text(target) or overlap_guard.overlaps_text(spoken):
            continue
        seen_targets.add(nt)

        # Ensure distractors truly never appear in target
        if any(d.lower() in target.lower() for d in distractors):
            continue

        sys_prompt = prompts.full_system_prompt(style, dictionary=dictionary, screen_names=screen_names)
        uid = hashlib.sha1(f"{cat}:{voice}:{spoken}".encode("utf-8")).hexdigest()[:10]
        specs.append(
            {
                "id": f"synth_{cat}_{len(specs)+1:05d}_{uid}",
                "category": cat,
                "source": "edge_tts",
                "voice": voice,
                "style": style,
                "spoken": spoken,
                "target": target,
                "dictionary": dictionary,
                "screen_names": screen_names,
                "distractors": distractors,
                "must_remove": must_remove,
                "must_keep": must_keep,
                "system_prompt": sys_prompt,
            }
        )
    return specs


def _save_flac_16k(samples: np.ndarray, sr: int, out_flac: Path, ffmpeg_bin: str) -> float:
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    samples = samples.astype(np.float32)
    if sr == 16000:
        sf.write(str(out_flac), samples, 16000, format="FLAC", subtype="PCM_16")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            sf.write(str(tmp_wav), samples, sr)
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ac", "1", "-ar", "16000", str(out_flac)],
                check=True,
            )
        finally:
            tmp_wav.unlink(missing_ok=True)
    info = sf.info(str(out_flac))
    return round(info.duration, 2)


def _convert_file_to_flac_16k(src_audio: Path, out_flac: Path, ffmpeg_bin: str) -> float:
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_audio),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(out_flac),
        ],
        check=True,
    )
    info = sf.info(str(out_flac))
    return round(info.duration, 2)


def build_real_rows_local(
    clean_count: int,
    verbatim_count: int,
    out_audio_dir: Path,
    shootout_json: Path,
    overlap_guard: EvalOverlapGuard,
    ffmpeg_bin: str,
    dry_run: bool,
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Uses disjoint real human clips from local shootout corpus for $0 local smoke tests."""
    if not shootout_json.exists():
        return []
    items = json.loads(shootout_json.read_text(encoding="utf-8"))
    disjoint = []
    for m in items:
        wav = Path(m["wav"])
        if not wav.exists():
            continue
        if overlap_guard.overlaps_audio(wav) or overlap_guard.overlaps_text(m["ref"]):
            audit["rejected_eval_overlap"] += 1
            continue
        if float(m.get("dur", 0.0)) < 0.8:
            audit["rejected_duration"] += 1
            continue
        disjoint.append(m)

    rows: list[dict[str, Any]] = []
    # First allocate clean spontaneous rows (preferring ami_spontaneous + cv_indian + cv_names)
    clean_candidates = [m for m in disjoint if m["bucket"] in ("ami_spontaneous", "cv_indian", "cv_names")]
    verbatim_candidates = [m for m in disjoint if m["bucket"] in ("cv_indian", "ami_short", "ami_spontaneous", "cv_names")]

    used_ids: set[str] = set()
    for m in clean_candidates:
        if len(rows) >= clean_count:
            break
        raw_ref = m["ref"]
        style = "POLISHED"
        cleaned = deterministic_clean_spontaneous(raw_ref, style=style)
        ok, reason = passes_meaning_preservation(raw_ref, cleaned)
        if not ok:
            audit["rejected_meaning_filter"][reason] = audit["rejected_meaning_filter"].get(reason, 0) + 1
            continue
        if overlap_guard.overlaps_text(cleaned):
            audit["rejected_eval_overlap"] += 1
            continue
        rid = f"real_clean_{m['id']}"
        flac_path = out_audio_dir / f"{rid}.flac"
        dur = round(float(m["dur"]), 2) if dry_run else _convert_file_to_flac_16k(Path(m["wav"]), flac_path, ffmpeg_bin)
        names = [n for n in (m.get("names") or []) if n.lower() in cleaned.lower()]
        sys_prompt = prompts.full_system_prompt(style, dictionary=names)
        rows.append(
            {
                "id": rid,
                "category": f"real_clean_{m['bucket']}",
                "source": f"local_{m['bucket']}",
                "voice": "human",
                "style": style,
                "audio_path": str(flac_path),
                "duration_sec": dur,
                "dictionary": names,
                "screen_names": [],
                "system_prompt": sys_prompt,
                "target": cleaned,
            }
        )
        used_ids.add(m["id"])

    verb_added = 0
    for m in verbatim_candidates:
        if verb_added >= verbatim_count:
            break
        if m["id"] in used_ids and len(verbatim_candidates) > len(used_ids):
            continue
        raw_ref = m["ref"].strip()
        target = raw_ref[0].upper() + raw_ref[1:].lower() if raw_ref.isupper() else raw_ref
        if overlap_guard.overlaps_text(target):
            audit["rejected_eval_overlap"] += 1
            continue
        rid = f"real_verbatim_{m['id']}"
        flac_path = out_audio_dir / f"{rid}.flac"
        dur = round(float(m["dur"]), 2) if dry_run else _convert_file_to_flac_16k(Path(m["wav"]), flac_path, ffmpeg_bin)
        rows.append(
            {
                "id": rid,
                "category": "verbatim_anchor",
                "source": f"local_{m['bucket']}",
                "voice": "human",
                "style": "VERBATIM",
                "audio_path": str(flac_path),
                "duration_sec": dur,
                "dictionary": [],
                "screen_names": [],
                "system_prompt": prompts.full_system_prompt("VERBATIM"),
                "target": target,
            }
        )
        verb_added += 1
    return rows


def _decode_hf_audio(audio: dict[str, Any], ffmpeg_bin: str) -> tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) bytes/path to 16 kHz mono float32 without torchcodec."""
    import io
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        try:
            arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                import librosa
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
                sr = 16000
            return np.asarray(arr, dtype=np.float32), int(sr)
        except Exception:
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            return np.frombuffer(proc.stdout, dtype=np.float32).copy(), 16000
    if path:
        proc = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy(), 16000
    raise ValueError("HF audio entry has neither bytes nor path")


def build_real_rows_hf(
    clean_count: int,
    verbatim_count: int,
    out_audio_dir: Path,
    overlap_guard: EvalOverlapGuard,
    ffmpeg_bin: str,
    dry_run: bool,
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    """Streams real human audio from AMI (ihm) + Common Voice (Indian & general) on RunPod."""
    from datasets import Audio, load_dataset  # imported lazily so local Mac mini never needs datasets

    rows: list[dict[str, Any]] = []
    ami_clean_target = int(clean_count * 0.65)
    cv_clean_target = clean_count - ami_clean_target
    ami_verb_target = verbatim_count // 2
    cv_verb_target = verbatim_count - ami_verb_target

    # 1. AMI ihm spontaneous meetings (streaming, decode=False avoids torchcodec)
    ami_ds = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True)
    ami_ds = ami_ds.cast_column("audio", Audio(decode=False))
    ami_clean_n = 0
    ami_verb_n = 0
    for idx, ex in enumerate(ami_ds):
        if ami_clean_n >= ami_clean_target and ami_verb_n >= ami_verb_target:
            break
        raw_text = (ex.get("text") or "").strip()
        try:
            arr, sr = _decode_hf_audio(ex["audio"], ffmpeg_bin)
        except Exception:
            continue
        dur = len(arr) / sr
        if dur < 1.0 or dur > 20.0 or float(np.sqrt(np.mean(arr**2))) < 1e-4:
            audit["rejected_duration"] += 1
            continue
        if overlap_guard.overlaps_text(raw_text):
            audit["rejected_eval_overlap"] += 1
            continue

        if ami_clean_n < ami_clean_target:
            style = "POLISHED" if (ami_clean_n % 3 != 0) else "CASUAL"
            cleaned = deterministic_clean_spontaneous(raw_text, style=style)
            ok, reason = passes_meaning_preservation(raw_text, cleaned)
            if not ok:
                audit["rejected_meaning_filter"][reason] = audit["rejected_meaning_filter"].get(reason, 0) + 1
                continue
            if overlap_guard.overlaps_text(cleaned):
                audit["rejected_eval_overlap"] += 1
                continue
            rid = f"ami_clean_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)
            rows.append(
                {
                    "id": rid,
                    "category": "real_clean_ami",
                    "source": "hf_ami_ihm",
                    "voice": "human",
                    "style": style,
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": [],
                    "screen_names": [],
                    "system_prompt": prompts.full_system_prompt(style),
                    "target": cleaned,
                }
            )
            ami_clean_n += 1
        elif ami_verb_n < ami_verb_target:
            target = raw_text[0].upper() + raw_text[1:].lower() if raw_text.isupper() else raw_text
            rid = f"ami_verbatim_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)
            rows.append(
                {
                    "id": rid,
                    "category": "verbatim_anchor",
                    "source": "hf_ami_ihm",
                    "voice": "human",
                    "style": "VERBATIM",
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": [],
                    "screen_names": [],
                    "system_prompt": prompts.full_system_prompt("VERBATIM"),
                    "target": target,
                }
            )
            ami_verb_n += 1

    # 2. Common Voice English (ungated mirror prioritizing Indian-English + general accents)
    cv_ds = None
    for repo in ("fsicoli/common_voice_17_0", "mozilla-foundation/common_voice_17_0"):
        try:
            cv_ds = load_dataset(repo, "en", split="train", streaming=True)
            cv_ds = cv_ds.cast_column("audio", Audio(decode=False))
            break
        except Exception as exc:
            print(f"[warn] could not open {repo}: {exc}", flush=True)
    if cv_ds is None:
        return rows
    cv_clean_n = 0
    cv_verb_n = 0
    for idx, ex in enumerate(cv_ds):
        if cv_clean_n >= cv_clean_target and cv_verb_n >= cv_verb_target:
            break
        sentence = (ex.get("sentence") or "").strip()
        if not sentence or len(sentence.split()) < 3:
            continue
        accent = (ex.get("accent") or "").lower()
        is_indian = "india" in accent or "south asia" in accent
        # Prioritize Indian accents for the first 40% of CV clean rows (bounded scan)
        if cv_clean_n < int(cv_clean_target * 0.4) and not is_indian and idx < 6000:
            continue
        try:
            arr, sr = _decode_hf_audio(ex["audio"], ffmpeg_bin)
        except Exception:
            continue
        dur = len(arr) / sr
        if dur < 1.0 or dur > 20.0 or float(np.sqrt(np.mean(arr**2))) < 1e-4:
            audit["rejected_duration"] += 1
            continue
        if overlap_guard.overlaps_text(sentence):
            audit["rejected_eval_overlap"] += 1
            continue

        if cv_clean_n < cv_clean_target:
            style = "POLISHED"
            rid = f"cv_clean_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)
            rows.append(
                {
                    "id": rid,
                    "category": "real_clean_cv_indian" if is_indian else "real_clean_cv",
                    "source": "hf_common_voice_17",
                    "voice": "human_indian" if is_indian else "human",
                    "style": style,
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": [],
                    "screen_names": [],
                    "system_prompt": prompts.full_system_prompt(style),
                    "target": sentence,
                }
            )
            cv_clean_n += 1
        elif cv_verb_n < cv_verb_target:
            rid = f"cv_verbatim_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)
            rows.append(
                {
                    "id": rid,
                    "category": "verbatim_anchor",
                    "source": "hf_common_voice_17",
                    "voice": "human_indian" if is_indian else "human",
                    "style": "VERBATIM",
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": [],
                    "screen_names": [],
                    "system_prompt": prompts.full_system_prompt("VERBATIM"),
                    "target": sentence,
                }
            )
            cv_verb_n += 1

    return rows


async def _synth_flac_one(text: str, voice: str, out_flac: Path, ffmpeg_bin: str, retries: int = 5) -> float:
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = Path(tmp.name)
    try:
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice)
                await comm.save(str(mp3_path))
                if mp3_path.stat().st_size > 200:
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
            await asyncio.sleep(1.0 * (attempt + 1))
        if last_err is not None:
            raise last_err
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp3_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(out_flac),
            ],
            check=True,
        )
        info = sf.info(str(out_flac))
        assert info.samplerate == 16000 and info.channels == 1
        return round(info.duration, 2)
    finally:
        mp3_path.unlink(missing_ok=True)


async def materialize_synthetic_rows(
    specs: list[dict[str, Any]],
    out_audio_dir: Path,
    ffmpeg_bin: str,
    dry_run: bool,
    concurrency: int = 6,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)

    async def one(spec: dict[str, Any]) -> dict[str, Any]:
        flac_path = out_audio_dir / f"{spec['id']}.flac"
        if dry_run:
            dur = round(max(1.2, len(spec["spoken"].split()) * 0.38), 2)
        elif flac_path.exists() and flac_path.stat().st_size > 1000:
            dur = round(sf.info(str(flac_path)).duration, 2)
        else:
            async with sem:
                dur = await _synth_flac_one(spec["spoken"], spec["voice"], flac_path, ffmpeg_bin)
        return {
            "id": spec["id"],
            "category": spec["category"],
            "source": spec["source"],
            "voice": spec["voice"],
            "style": spec["style"],
            "audio_path": str(flac_path),
            "duration_sec": dur,
            "dictionary": spec["dictionary"],
            "screen_names": spec["screen_names"],
            "system_prompt": spec["system_prompt"],
            "target": spec["target"],
            "_must_remove": spec.get("must_remove", []),
            "_must_keep": spec.get("must_keep", []),
            "_distractors": spec.get("distractors", []),
        }

    return await asyncio.gather(*(one(s) for s in specs))


def audit_and_filter_rows(
    rows: list[dict[str, Any]],
    overlap_guard: EvalOverlapGuard,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Applies strict final quality gates to every training row before writing."""
    clean_rows: list[dict[str, Any]] = []
    gate_failures: list[dict[str, Any]] = []

    for r in rows:
        reasons: list[str] = []
        target = (r.get("target") or "").strip()
        if not target:
            reasons.append("empty_target")
        if overlap_guard.overlaps_text(target):
            reasons.append("eval_text_overlap")
        expected_sys = prompts.full_system_prompt(
            r["style"], dictionary=r.get("dictionary") or (), screen_names=r.get("screen_names") or ()
        )
        if r.get("system_prompt") != expected_sys:
            reasons.append("system_prompt_mismatch")

        for tok in r.get("_must_remove") or []:
            if re.search(r"(?<![a-z0-9])" + re.escape(tok.lower()) + r"(?![a-z0-9])", target.lower()):
                reasons.append(f"leaked_must_remove:{tok}")
        for tok in r.get("_must_keep") or []:
            if tok.lower() not in target.lower():
                reasons.append(f"missing_must_keep:{tok}")
        for d in r.get("_distractors") or []:
            if d.lower() in target.lower():
                reasons.append(f"distractor_in_target:{d}")

        if not dry_run:
            ap = Path(r["audio_path"])
            if not ap.exists():
                reasons.append("missing_audio")
            else:
                info = sf.info(str(ap))
                if info.samplerate != 16000 or info.channels != 1:
                    reasons.append(f"bad_audio_fmt:{info.samplerate}Hz_{info.channels}ch")
                if info.duration < 0.4 or info.duration > 25.0:
                    reasons.append(f"bad_duration:{info.duration:.2f}s")
                else:
                    wav, _ = sf.read(str(ap), dtype="float32")
                    rms = float(np.sqrt(np.mean(wav**2))) if len(wav) else 0.0
                    if rms < 1e-4:
                        reasons.append("silent_audio")

        if reasons:
            gate_failures.append({"id": r["id"], "reasons": reasons})
            continue

        clean_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "source": r["source"],
                "voice": r["voice"],
                "style": r["style"],
                "audio_path": r["audio_path"],
                "duration_sec": float(r["duration_sec"]),
                "dictionary": list(r.get("dictionary") or []),
                "screen_names": list(r.get("screen_names") or []),
                "system_prompt": r["system_prompt"],
                "target": target,
            }
        )

    return clean_rows, {"gate_failures_count": len(gate_failures), "gate_failures_sample": gate_failures[:10]}


def write_outputs(rows: list[dict[str, Any]], out_dir: Path, stats: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "manifest.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    table = pa.Table.from_pylist(rows)
    parquet_path = out_dir / "train.parquet"
    pq.write_table(table, parquet_path)

    stats_path = out_dir / "audit_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "train_data")
    ap.add_argument("--eval-manifest", type=Path, default=DEFAULT_EVAL_MANIFEST)
    ap.add_argument("--shootout-json", type=Path, default=DEFAULT_SHOOTOUT_JSON)
    ap.add_argument("--target-rows", type=int, default=10000, help="Full training set size (default 10000)")
    ap.add_argument("--sample", type=int, default=0, help="Local smoke test size (overrides --target-rows)")
    ap.add_argument("--dry-run", action="store_true", help="Build metadata/prompts without synthesizing audio")
    ap.add_argument(
        "--real-source",
        choices=["auto", "hf", "local", "none"],
        default="auto",
        help="Where to source real human audio (default 'auto': local for <=100 rows, hf otherwise)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ffmpeg", default=FFMPEG_BIN)
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    total_rows = args.sample if args.sample > 0 else args.target_rows
    real_source = args.real_source
    if real_source == "auto":
        real_source = "local" if total_rows <= 100 else "hf"

    verbatim_target = max(1, round(total_rows * 0.15)) if real_source != "none" else 0
    real_clean_target = max(1, round(total_rows * 0.35)) if real_source != "none" else 0
    synth_target = max(0, total_rows - verbatim_target - real_clean_target)

    overlap_guard = EvalOverlapGuard(args.eval_manifest)
    audio_dir = args.out_dir / "audio"
    audit: dict[str, Any] = {
        "requested_rows": total_rows,
        "real_source": real_source,
        "dry_run": args.dry_run,
        "rejected_eval_overlap": 0,
        "rejected_duration": 0,
        "rejected_meaning_filter": {},
    }

    real_rows: list[dict[str, Any]] = []
    if real_source == "local":
        real_rows = build_real_rows_local(
            clean_count=real_clean_target,
            verbatim_count=verbatim_target,
            out_audio_dir=audio_dir,
            shootout_json=args.shootout_json,
            overlap_guard=overlap_guard,
            ffmpeg_bin=args.ffmpeg,
            dry_run=args.dry_run,
            audit=audit,
        )
    elif real_source == "hf":
        real_rows = build_real_rows_hf(
            clean_count=real_clean_target,
            verbatim_count=verbatim_target,
            out_audio_dir=audio_dir,
            overlap_guard=overlap_guard,
            ffmpeg_bin=args.ffmpeg,
            dry_run=args.dry_run,
            audit=audit,
        )

    # Top up synthetic rows if local real pool was smaller than requested
    remaining_synth = max(synth_target, total_rows - len(real_rows))
    synth_specs = make_synthetic_specs(remaining_synth, seed=args.seed, overlap_guard=overlap_guard)
    synth_rows = asyncio.run(
        materialize_synthetic_rows(
            synth_specs,
            out_audio_dir=audio_dir,
            ffmpeg_bin=args.ffmpeg,
            dry_run=args.dry_run,
            concurrency=args.concurrency,
        )
    )

    combined = real_rows + synth_rows
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    verified_rows, gate_stats = audit_and_filter_rows(combined, overlap_guard, dry_run=args.dry_run)

    by_category: dict[str, int] = {}
    by_style: dict[str, int] = {}
    by_voice: dict[str, int] = {}
    total_sec = 0.0
    total_bytes = 0
    for r in verified_rows:
        by_category[r["category"]] = by_category.get(r["category"], 0) + 1
        by_style[r["style"]] = by_style.get(r["style"], 0) + 1
        by_voice[r["voice"]] = by_voice.get(r["voice"], 0) + 1
        total_sec += r["duration_sec"]
        if not args.dry_run and Path(r["audio_path"]).exists():
            total_bytes += Path(r["audio_path"]).stat().st_size

    stats = {
        **audit,
        **gate_stats,
        "final_rows": len(verified_rows),
        "eval_overlap_verified": 0,
        "total_audio_hours": round(total_sec / 3600.0, 3),
        "total_audio_mb": round(total_bytes / (1024 * 1024), 2),
        "by_category": dict(sorted(by_category.items())),
        "by_style": dict(sorted(by_style.items())),
        "by_voice": dict(sorted(by_voice.items())),
    }
    write_outputs(verified_rows, args.out_dir, stats)

    print(f"Built {len(verified_rows)} verified training rows in {args.out_dir}")
    print(f"  Audio: {stats['total_audio_hours']:.3f} hrs ({stats['total_audio_mb']:.2f} MB)")
    print(f"  Quality gate failures: {stats['gate_failures_count']}")
    print(f"  Eval overlap: {stats['eval_overlap_verified']}")
    print(f"  By style: {stats['by_style']}")
    print(f"  By category: {stats['by_category']}")
    return 0 if stats["gate_failures_count"] == 0 and len(verified_rows) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
