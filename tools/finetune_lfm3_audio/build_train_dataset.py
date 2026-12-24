#!/usr/bin/env python3
"""Production audio-to-clean-text training dataset builder for LFM3-Audio-2B LoRA.

Builds up to ~10,000 zero-noise audio -> clean-text training rows:
  - ~18.5% real human spontaneous/accented speech (AMI ihm >= 18% + Common Voice Indian/general)
    with deterministic filler stripping + strict meaning/negation preservation gates.
  - ~73.5% diverse 8-voice edge_tts synthetic cleanup pairs covering multi-sentence
    conversational punctuation & soft self-corrections (~25.5%), dictionary & on-screen
    name biasing with distractors (16%), fillers (8%), restarts (7%), spoken numbers/digits (7%),
    no-chat questions/imperatives (6%), and casual vs polished style (4%).
  - ~8% verbatim ASR anchor rows ("Perform ASR in English.") on real human audio so
    acoustic hearing never regresses.

Supports fast local smoke testing (`--sample 24` or `--dry-run`) without downloading
multi-GB datasets onto the Mac mini, and full generation on RunPod (`--real-source hf`).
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


_REPAIR_ONLY_NEGATIONS = {"no", "not"}


def passes_meaning_preservation(
    raw_text: str,
    clean_text: str,
    allow_restart: bool = False,
) -> tuple[bool, str]:
    """Strict gate ensuring cleaning never drops meaning words or negations.

    When `allow_restart=True` (restarts and soft self-corrections), retracted
    false-start words and repair-marker negations ('no', 'not') may be removed
    while real negations ('don't', 'won't', 'never', etc.) remain protected.
    """
    raw_w = norm_words(raw_text)
    clean_w = norm_words(clean_text)
    if len(clean_w) < 2:
        return False, "too_short"
    min_len_ratio = 0.25 if allow_restart else 0.45
    if len(clean_w) < len(raw_w) * min_len_ratio:
        return False, "excessive_drop"
    raw_neg = negations_in(raw_text)
    clean_neg = negations_in(clean_text)
    if allow_restart:
        raw_neg = raw_neg - _REPAIR_ONLY_NEGATIONS
    if not raw_neg.issubset(clean_neg):
        return False, f"dropped_negation:{sorted(raw_neg - clean_neg)}"
    raw_c = content_words(raw_text)
    clean_c = content_words(clean_text)
    if raw_c:
        retained = len(raw_c & clean_c) / len(raw_c)
        min_ret = 0.40 if allow_restart else 0.85
        if retained < min_ret:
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


_MSP_INTRO_MARKERS = [
    "Cool",
    "Hey",
    "Yeah",
    "Honestly",
    "Actually",
    "Wait",
    "By the way",
    "Alright",
    "Quick note",
    "Good news",
]

_MSP_FILLERS = ["um", "uh", "you know", "like", "sort of"]

# Soft mid-sentence self-corrections across 4 conversational repair patterns:
# (domain, lead_in, wrong_phrase, repair_cue, right_phrase, trail_out, must_remove_cues)
_MSP_SOFT_CORRECTIONS: list[tuple[str, str, str, str, str, str, list[str]]] = [
    (
        "eng",
        "I pushed",
        "a small patch",
        "not a patch, but",
        "the staged commit",
        "for the {topic} in {env}",
        ["small patch", "not a patch"],
    ),
    (
        "eng",
        "we shipped",
        "a quick hotfix",
        "not a hotfix, but",
        "the full config update",
        "for {tech} before noon",
        ["quick hotfix", "not a hotfix"],
    ),
    (
        "eng",
        "I saw",
        "a hard crash",
        "not really a crash, more like",
        "a brief UI stall",
        "on the {topic} build",
        ["hard crash", "not really a crash"],
    ),
    (
        "eng",
        "we ran into",
        "a full outage",
        "not really an outage, more like",
        "a slow timeout",
        "when {tech} spikes under load",
        ["full outage", "not really an outage"],
    ),
    (
        "eng",
        "I sent",
        "the raw logs",
        "wait no,",
        "the parsed latency traces",
        "over to {person} on Slack",
        ["raw logs", "wait no"],
    ),
    (
        "eng",
        "we deployed it",
        "to the dev cluster",
        "well not the dev cluster,",
        "to the canary build",
        "so {person} can verify {tech} first",
        ["dev cluster", "well not"],
    ),
    (
        "eng",
        "I updated",
        "the old schema",
        "wait no,",
        "the migration script",
        "that feeds our {topic}",
        ["old schema", "wait no"],
    ),
    (
        "social",
        "I booked dinner",
        "at 7",
        "well not 7,",
        "at 7:30",
        "near {city} so nobody has to rush",
        ["well not"],
    ),
    (
        "social",
        "we're grabbing",
        "the early train",
        "wait no,",
        "the 5:15 express",
        "into {city} right after work",
        ["early train", "wait no"],
    ),
    (
        "social",
        "I picked up",
        "a full crate",
        "not really a crate, more like",
        "two bags of snacks",
        "for the drive with {person}",
        ["full crate", "not really a crate"],
    ),
    (
        "social",
        "we planned",
        "a big hike",
        "not really a hike, more like",
        "an easy coastal walk",
        "out by {city} on {day}",
        ["big hike", "not really a hike"],
    ),
    (
        "social",
        "I reserved",
        "a patio table",
        "wait no,",
        "a quiet booth inside",
        "for {person} and the rest of the group",
        ["patio table", "wait no"],
    ),
    (
        "work",
        "I drafted",
        "a rough slide deck",
        "not a slide deck, but",
        "a two-page brief",
        "for {person} ahead of {day}",
        ["slide deck", "not a slide deck"],
    ),
    (
        "work",
        "we set the review",
        "for {alt_day}",
        "well not {alt_day},",
        "for {day}",
        "so everyone can finish the {topic}",
        ["well not", "{alt_day}"],
    ),
    (
        "work",
        "I trimmed the budget",
        "to 400",
        "well not 400,",
        "to 450",
        "after checking the {tech} invoice",
        ["well not", "400"],
    ),
    (
        "work",
        "they asked for",
        "a formal audit",
        "not really an audit, more like",
        "a quick walkthrough",
        "of our {topic} and {tech} setup",
        ["formal audit", "not really an audit"],
    ),
    (
        "notes",
        "I logged",
        "a minor blocker",
        "not a blocker, but",
        "a follow-up item",
        "on the {topic} board for {person}",
        ["minor blocker", "not a blocker"],
    ),
    (
        "notes",
        "we kept",
        "the old checklist",
        "wait no,",
        "the updated runbook",
        "pinned at the top of {tech}",
        ["old checklist", "wait no"],
    ),
]

# Non-correction openers by domain: (domain, clause_body)
_MSP_OPENERS: list[tuple[str, str]] = [
    ("eng", "I just wrapped up the {topic} cleanup and pushed the branch to {env}"),
    ("eng", "the latest {tech} build finished cleanly and latency dropped across the board"),
    ("eng", "I checked the {topic} numbers with {person} after the morning deploy"),
    ("eng", "we finally tracked down that flaky test in the {topic} pipeline"),
    ("eng", "I'm testing the new {tech} integration right now and everything feels snappy"),
    ("eng", "the {env} cluster looks stable after {person} rolled out the {tech} tweak"),
    ("social", "I'm heading over to {city} right after my last call wraps up"),
    ("social", "I just spoke with {person} about dinner plans for {day} evening"),
    ("social", "traffic through {city} is clearing up faster than I expected today"),
    ("social", "I finally got the weekend tickets sorted out for {person} and everyone else"),
    ("social", "we're almost done packing and should be out the door in 10 minutes"),
    ("social", "I swung by the market near {city} on my way back from the gym"),
    ("work", "I shared the updated {topic} notes with {person} before lunch today"),
    ("work", "the partner team signed off on our {day} milestone without extra changes"),
    ("work", "I went through the {tech} renewal numbers and flagged two line items"),
    ("work", "we have a clean slot on {day} morning to walk through the {topic}"),
    ("work", "I finished updating the launch brief so {person} has the latest timeline"),
    ("notes", "let's keep the {topic} scope tight so we finish before {day} afternoon"),
    ("notes", "I grouped all the open {tech} bugs into one triage list for {person}"),
    ("notes", "remember to archive the old {env} snapshots after the benchmark finishes"),
]

# Subordinate-clause comma sentences by domain
_MSP_SUBORDINATES: list[tuple[str, str]] = [
    ("eng", "Once the build finishes, I'll check the logs, latency curves, and memory usage on {env}."),
    ("eng", "If the smoke test passes, we can merge the {topic} fix and tag {env} tonight."),
    ("eng", "When you pull the branch, watch the startup time, CPU load, and error rate in {tech}."),
    ("eng", "Since {person} already tested {tech}, we don't need to re-run the full nightly sweep."),
    ("eng", "Before we flip the flag in {env}, let's verify retries, timeouts, and fallback paths."),
    ("eng", "While the benchmark runs, I'll tidy up the {topic} docs and ping {person}."),
    ("social", "If you're free after 6, we can grab coffee, catch up, and walk over together."),
    ("social", "When you pass the store, could you pick up limes, cilantro, and sparkling water?"),
    ("social", "Once {person} lands in {city}, we'll head straight to the restaurant before it fills up."),
    ("social", "Since we have a free morning on {day}, let's grab pastries, coffee, and walk the trail."),
    ("social", "Before we leave {city}, I need to drop off a package, grab gas, and call {person}."),
    ("work", "Once {person} signs off, I'll send the timeline, budget summary, and rollout plan to everyone."),
    ("work", "If the client prefers {day}, we can move the kickoff and tighten the {topic} deck."),
    ("work", "Since the {topic} landed early, we have room to review pricing, staffing, and launch risks."),
    ("work", "Before the {day} standup, I'll double check the {tech} metrics and share a short recap."),
    ("work", "When you get a moment, please review the contract terms, dates, and deliverables."),
    ("notes", "Once the {topic} is locked, assign cleanup, QA verification, and release notes to {person}."),
    ("notes", "If anything stalls in {env}, roll back the {tech} change and note the timestamp."),
    ("notes", "Before {day} ends, review the open action items, owner names, and target dates."),
]

# Oxford / list comma sentences by domain (used when not already carrying a list)
_MSP_LISTS: list[tuple[str, str]] = [
    ("eng", "I also verified the cache hit rate, cold start timing, and battery impact in {tech}."),
    ("eng", "We need {person} to check the schema, the alert rules, and the rollback script."),
    ("eng", "The patch cleans up logging, queue retries, and audio buffering across {env}."),
    ("social", "We still need oat milk, sourdough, and avocados before dinner on {day}."),
    ("social", "I packed jackets, chargers, and extra water for the drive out to {city}."),
    ("work", "That covers the milestones, budget caps, and open questions for {person}."),
    ("work", "Please include the summary table, risk notes, and next steps in the {day} email."),
    ("notes", "Keep the checklist focused on latency, accuracy, and memory footprint for {tech}."),
]

# Back-to-back 2-question closers by domain
_MSP_TWO_QUESTIONS: list[tuple[str, str]] = [
    ("eng", "What do you think? How is it looking on your end?"),
    ("eng", "Did that show up in your logs too? Should we hold the {env} cut?"),
    ("eng", "Are the latency numbers holding up? Should we run one more pass in {tech}?"),
    ("eng", "Does the {topic} diff look clean to you? Ready to ship before {day}?"),
    ("eng", "Did you catch any regressions on your device? Should I loop in {person}?"),
    ("social", "Does that timing work for you? Want me to grab a table first?"),
    ("social", "Are you still up for {city} on {day}? Should we invite {person} too?"),
    ("social", "Do we still have coffee beans at home? Should I swing by the bakery too?"),
    ("social", "What time are you wrapping up? Want to meet near {city} around 6:30?"),
    ("work", "Does this plan look reasonable to you? Should we send it before {day}?"),
    ("work", "Did {person} reply on the {topic} thread? Should we schedule a quick sync?"),
    ("work", "Are we aligned on the {day} timeline? Anything else we should add?"),
    ("notes", "Did we cover every blocker for {day}? Should {person} own the follow-up?"),
]

# Single trailing question closers by domain
_MSP_ONE_QUESTION: list[tuple[str, str]] = [
    ("eng", "Can you take a quick look before we tag {env}?"),
    ("eng", "Should we keep {tech} enabled for the {day} rollout?"),
    ("eng", "Want me to share the profiling trace with {person}?"),
    ("social", "Can you text me once you're on your way?"),
    ("social", "Want me to pick anything else up before {day}?"),
    ("social", "Should we check if {person} needs a ride from {city}?"),
    ("work", "Could you confirm the {day} slot works for {person}?"),
    ("work", "Do you want any extra numbers added to the {topic} brief?"),
    ("notes", "Can we revisit the {topic} priority after {day}?"),
]

# Short declarative wrap-ups by domain (casual style drops final period cleanly)
_MSP_DECLARATIVE_CLOSERS: list[tuple[str, str]] = [
    ("eng", "I'll keep an eye on {env} tonight."),
    ("eng", "Ping me if anything looks off."),
    ("eng", "I'll share the final chart after lunch."),
    ("social", "Just text me when you head out."),
    ("social", "See you over there soon."),
    ("social", "Let me know if plans change."),
    ("work", "I'll follow up with {person} tomorrow."),
    ("work", "Let me know if you want edits."),
    ("notes", "Review this again before {day}."),
]


def _allocate_quotas(total: int, categories: list[str], weights: list[float]) -> list[str]:
    """Deterministic largest-remainder quota allocation across categories."""
    if total <= 0:
        return []
    w_sum = sum(weights)
    exact = [total * (w / w_sum) for w in weights]
    counts = [int(x) for x in exact]
    remainder = total - sum(counts)
    order = sorted(range(len(categories)), key=lambda i: (exact[i] - counts[i]), reverse=True)
    for idx in order[:remainder]:
        counts[idx] += 1
    schedule: list[str] = []
    for cat, cnt in zip(categories, counts):
        schedule.extend([cat] * cnt)
    return schedule


def _inject_filler_into_sentence(
    sentence: str,
    filler: str,
    rng: random.Random,
) -> str:
    """Injects a natural conversational filler after an early comma or clause boundary."""
    if ", " in sentence:
        head, tail = sentence.split(", ", 1)
        if rng.random() < 0.65:
            return f"{head}, {filler}, {tail}"
    words = sentence.split()
    if len(words) >= 6:
        pos = rng.randint(2, min(5, len(words) - 2))
        return " ".join(words[:pos]) + f", {filler}, " + " ".join(words[pos:])
    return f"{filler.capitalize()}, {sentence[0].lower()}{sentence[1:]}"


_FAST_TTS_RATES: tuple[str, ...] = ("+10%", "+14%", "+18%")
# Strip commas, periods, and question marks unless a period/comma sits between two digits (e.g., $42.50, 1,000).
_TTS_PAUSE_PUNCT_RE = re.compile(r"(?!(?<=\d)[.,](?=\d))[.,?]")


def _strip_tts_pause_punct(text: str) -> str:
    """Strips pause-inducing punctuation (commas, periods, question marks) for TTS
    while keeping apostrophes, colons (e.g. 7:30), and numeric decimals (e.g. $42.50) intact.
    """
    return re.sub(r"\s+", " ", _TTS_PAUSE_PUNCT_RE.sub("", text)).strip()


def _build_multi_sentence_punct_item(
    rng: random.Random,
    person: str,
    tech: str,
    city: str,
    topic: str,
    env: str,
    day: str,
    alt_day: str,
) -> tuple[str, str, str, list[str], list[str], list[str], list[str], list[str], bool, str]:
    """Composes a coherent 20-65 word (2-4 sentence) conversational dictation pair."""
    style = "POLISHED" if rng.random() < 0.75 else "CASUAL"
    domain = rng.choice(["eng", "eng", "social", "work", "notes"])
    ctx = dict(person=person, tech=tech, city=city, topic=topic, env=env, day=day, alt_day=alt_day)

    intro = rng.choice(_MSP_INTRO_MARKERS)
    has_soft_corr = rng.random() < 0.30
    must_remove: list[str] = []

    # Sentence 1: Intro discourse marker + main statement (or soft self-correction)
    if has_soft_corr:
        dom_sc = [x for x in _MSP_SOFT_CORRECTIONS if x[0] == domain]
        _, lead_in, wrong_ph, repair_cue, right_ph, trail_out, sc_rem = rng.choice(dom_sc)
        wrong_fmt = wrong_ph.format(**ctx)
        repair_fmt = repair_cue.format(**ctx)
        right_fmt = right_ph.format(**ctx)
        trail_fmt = trail_out.format(**ctx)
        s1_spoken = f"{intro}, {lead_in} {wrong_fmt}, {repair_fmt} {right_fmt} {trail_fmt}."
        s1_clean = f"{intro}, {lead_in} {right_fmt} {trail_fmt}."
        for tok in sc_rem:
            tok_fmt = tok.format(**ctx)
            if tok_fmt.lower() not in s1_clean.lower():
                must_remove.append(tok_fmt)
    else:
        dom_open = [x[1] for x in _MSP_OPENERS if x[0] == domain]
        opener = rng.choice(dom_open).format(**ctx)
        s1_spoken = f"{intro}, {opener}."
        s1_clean = f"{intro}, {opener}."

    # Sentence 2: Subordinate-clause comma sentence (or Oxford list)
    dom_subs = [x[1] for x in _MSP_SUBORDINATES if x[0] == domain]
    dom_lists = [x[1] for x in _MSP_LISTS if x[0] == domain]
    s2_clean = rng.choice(dom_subs).format(**ctx)
    s2_spoken = s2_clean

    # Optional extra list sentence when target is short so total stays comfortably 25-55 words
    mid_sentences_clean = [s2_clean]
    mid_sentences_spoken = [s2_spoken]
    if dom_lists and rng.random() < 0.30 and len(norm_words(s1_clean + " " + s2_clean)) < 32:
        list_sent = rng.choice(dom_lists).format(**ctx)
        mid_sentences_clean.append(list_sent)
        mid_sentences_spoken.append(list_sent)

    # Closing sentence(s): 2 consecutive questions (~40%), 1 question (~35%), or declarative (~25%)
    r_close = rng.random()
    if r_close < 0.40:
        closer_clean = rng.choice([x[1] for x in _MSP_TWO_QUESTIONS if x[0] == domain]).format(**ctx)
    elif r_close < 0.75:
        closer_clean = rng.choice([x[1] for x in _MSP_ONE_QUESTION if x[0] == domain]).format(**ctx)
    else:
        closer_clean = rng.choice([x[1] for x in _MSP_DECLARATIVE_CLOSERS if x[0] == domain]).format(**ctx)
    closer_spoken = closer_clean

    # Inject 1-2 natural conversational fillers into spoken version (~75% of clips)
    combined_clean_low = " ".join([s1_clean, *mid_sentences_clean, closer_clean]).lower()
    safe_fillers = [f for f in _MSP_FILLERS if f not in combined_clean_low]
    if safe_fillers and rng.random() < 0.78:
        f1 = rng.choice(safe_fillers)
        s1_spoken = _inject_filler_into_sentence(s1_spoken, f1, rng)
        must_remove.append(f1)
        remaining_f = [f for f in safe_fillers if f != f1]
        if remaining_f and rng.random() < 0.45:
            f2 = rng.choice(remaining_f)
            mid_sentences_spoken[0] = _inject_filler_into_sentence(mid_sentences_spoken[0], f2, rng)
            must_remove.append(f2)

    spoken = " ".join([s1_spoken, *mid_sentences_spoken, closer_spoken])
    target = " ".join([s1_clean, *mid_sentences_clean, closer_clean])

    # CASUAL keeps all commas, question marks, and internal sentence splits,
    # dropping only the trailing period on a short final declarative sentence.
    if style == "CASUAL" and target.endswith(".") and not target.endswith(".."):
        last_sent = closer_clean
        if len(norm_words(last_sent)) <= 9:
            target = target[:-1]
    target = prompts.post_process(target, style)

    # Vocabulary biasing (~45% of multi-sentence clips include dict/screen names + distractors)
    dictionary: list[str] = []
    screen_names: list[str] = []
    distractors: list[str] = []
    if rng.random() < 0.45:
        if tech in target:
            dictionary.append(tech)
        if person in target:
            screen_names.append(person)
        if city in target and city not in screen_names:
            dictionary.append(city)
        if dictionary or screen_names:
            distractors = _pick_disjoint_distractors(rng, target, count=4)
            dictionary = dictionary + distractors[:2]
            screen_names = screen_names + distractors[2:]
            rng.shuffle(dictionary)
            rng.shuffle(screen_names)

    must_keep = [intro]
    for cand in (person, tech, city):
        if cand.lower() in target.lower():
            must_keep.append(cand)
    must_remove = [
        tok for tok in dict.fromkeys(must_remove)
        if not re.search(r"(?<![a-z0-9])" + re.escape(tok.lower()) + r"(?![a-z0-9])", target.lower())
    ]

    # Fast-continuous speech augmentation (~60% of multi_sentence_punct rows):
    # strip commas/periods/question marks from TTS input and use a faster conversational rate
    # so TTS does not insert artificial ~400ms pauses at every boundary while target stays punctuated.
    tts_rate = "+0%"
    if rng.random() < 0.60:
        spoken = _strip_tts_pause_punct(spoken)
        tts_rate = rng.choice(_FAST_TTS_RATES)

    return (
        style,
        spoken,
        target,
        dictionary,
        screen_names,
        distractors,
        must_remove,
        must_keep,
        has_soft_corr,
        tts_rate,
    )


def make_synthetic_specs(
    count: int,
    seed: int,
    overlap_guard: EvalOverlapGuard,
) -> list[dict[str, Any]]:
    """Generates `count` diverse, zero-noise synthetic cleanup pairs."""
    rng = random.Random(seed)
    # Synthetic shares matching overall dataset targets (73.5% synthetic total):
    # multi_sentence_punct ~25.5%, names_dict 16%, fillers 8%, restarts 7%,
    # numbers_digits 7%, no_chat_guard 6%, casual_vs_polished 4%.
    categories = [
        "multi_sentence_punct",
        "names_dict",
        "fillers",
        "restarts",
        "numbers_digits",
        "no_chat_guard",
        "casual_vs_polished",
    ]
    weights = [25.5, 16.0, 8.0, 7.0, 7.0, 6.0, 4.0]
    cat_schedule = _allocate_quotas(count, categories, weights)
    rng.shuffle(cat_schedule)

    specs: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    sched_idx = 0
    attempts = 0
    max_attempts = max(count * 30, 600)

    while len(specs) < count and attempts < max_attempts:
        attempts += 1
        cat = cat_schedule[sched_idx] if sched_idx < len(cat_schedule) else rng.choices(categories, weights=weights, k=1)[0]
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
        has_soft_corr = False
        tts_rate = "+0%"

        if cat == "multi_sentence_punct":
            (
                style,
                spoken,
                target,
                dictionary,
                screen_names,
                distractors,
                must_remove,
                must_keep,
                has_soft_corr,
                tts_rate,
            ) = _build_multi_sentence_punct_item(
                rng, person=person, tech=tech, city=city, topic=topic, env=env, day=day1, alt_day=day2
            )
            wc_t = len(norm_words(target))
            wc_s = len(norm_words(spoken))
            if wc_t < 20 or wc_t > 62 or wc_s < 20 or wc_s > 65:
                continue
            ok, _ = passes_meaning_preservation(spoken, target, allow_restart=has_soft_corr)
            if not ok:
                continue

        elif cat == "fillers":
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
        uid_src = f"{cat}:{voice}:{spoken}" if tts_rate == "+0%" else f"{cat}:{voice}:{tts_rate}:{spoken}"
        uid = hashlib.sha1(uid_src.encode("utf-8")).hexdigest()[:10]
        specs.append(
            {
                "id": f"synth_{cat}_{len(specs)+1:05d}_{uid}",
                "category": cat,
                "source": "edge_tts",
                "voice": voice,
                "rate": tts_rate,
                "style": style,
                "spoken": spoken,
                "target": target,
                "dictionary": dictionary,
                "screen_names": screen_names,
                "distractors": distractors,
                "must_remove": must_remove,
                "must_keep": must_keep,
                "has_soft_correction": has_soft_corr,
                "system_prompt": sys_prompt,
            }
        )
        sched_idx += 1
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
    ami_clean_target = round(clean_count * 0.96)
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


async def _synth_flac_one(
    text: str,
    voice: str,
    out_flac: Path,
    ffmpeg_bin: str,
    retries: int = 5,
    rate: str = "+0%",
) -> float:
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = Path(tmp.name)
    try:
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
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
                dur = await _synth_flac_one(
                    spec["spoken"],
                    spec["voice"],
                    flac_path,
                    ffmpeg_bin,
                    rate=spec.get("rate", "+0%"),
                )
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
            "_spoken": spec.get("spoken", ""),
            "_has_soft_correction": bool(spec.get("has_soft_correction", False)),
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

        spoken_raw = r.get("_spoken") or ""
        if spoken_raw and r["category"] in ("multi_sentence_punct", "fillers", "restarts"):
            allow_restart = r["category"] == "restarts" or bool(r.get("_has_soft_correction"))
            ok_mp, mp_reason = passes_meaning_preservation(spoken_raw, target, allow_restart=allow_restart)
            if not ok_mp:
                reasons.append(f"meaning_preservation:{mp_reason}")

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

    verbatim_target = max(1, round(total_rows * 0.08)) if real_source != "none" else 0
    real_clean_target = max(1, round(total_rows * 0.188)) if real_source != "none" else 0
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
