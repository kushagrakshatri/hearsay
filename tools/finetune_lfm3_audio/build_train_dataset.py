#!/usr/bin/env python3
"""Production audio-to-clean-text training dataset builder for LFM3-Audio-2B LoRA (v3).

Builds ~4,000 (default) zero-noise audio -> clean-text training rows with a 48% real / 52% synthetic balance:
  - 34% real human spontaneous/accented speech (50% AMI ihm + 50% Common Voice 17.0 English,
    prioritizing Indian/South Asian accents for 50% of CV rows, plus real-audio proper-noun
    biasing on ~35% of CV clean rows and negative distractors on ~15% of CV clean rows).
  - 14% verbatim ASR anchor rows ("Perform ASR in English.") on real human audio (50% AMI +
    50% Common Voice with 50% Indian-English priority) so acoustic hearing never regresses.
  - 52% diverse 8-voice edge_tts synthetic cleanup pairs:
    names_dict (14.0%, including hyphenated & mixed-case brand/tech names),
    restarts (11.0%, ~50% explicit cues + ~50% unmarked conversational mid-sentence pivots),
    multi_sentence_punct (11.0%), fillers (6.0%), numbers_digits (4.0%),
    no_chat_guard (3.5%), and casual_vs_polished (2.5%).
  - Optional `--user-recordings-zip` ingestion (70% `real_user_clean` train / 30% held-out
    `user_eval_manifest.jsonl` guarded against train leakage).

Supports fast local smoke testing (`--sample 20` or `--dry-run`) without downloading
multi-GB datasets onto the Mac mini, and full generation on RunPod (`--real-source hf`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

try:
    import edge_tts
except ImportError:
    edge_tts = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prompts  # noqa: E402

DEFAULT_EVAL_MANIFEST = SCRIPT_DIR / "eval_data/manifest.jsonl"
DEFAULT_SHOOTOUT_JSON = Path("/Users/kushagrakshatri/hearsay-shootout/audio_manifest.json")
FALLBACK_SHOOTOUT_JSON = Path("/Users/kushagrakshatri/hearsay-shootout/parakeet_results.json")
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"
DEFAULT_TEACHER_URL = "https://inference-api.nousresearch.com/v1/chat/completions"
DEFAULT_TEACHER_MODEL = "anthropic/claude-sonnet-5.6"
DEFAULT_TEACHER_API_KEY_ENV = "OPENAI_API_KEY"
_INTERNAL_PUNCT_RE = re.compile(r"[.,?!;:]")
_FULL_CLAUSE_DISCARD_RE = re.compile(r"\b(?:scratch that|never mind|forget that)\b", re.I)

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


def has_adequate_internal_punctuation(text: str, min_words: int = 15) -> bool:
    """Punctuation-quality guard: rejects >min_words outputs with zero internal [.,?!;:]."""
    s = (text or "").strip()
    if len(s.split()) <= min_words:
        return True
    body = s[:-1] if len(s) > 1 else ""
    return _INTERNAL_PUNCT_RE.search(body) is not None


def normalize_teacher_url(url: str) -> str:
    """Normalizes an OpenAI-compatible base or completions URL to .../chat/completions."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return DEFAULT_TEACHER_URL
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def build_teacher_system_prompt(style: str = "POLISHED") -> str:
    """Strict teacher prompt for restoring punctuation & cleaning spontaneous AMI transcripts."""
    style_norm = (style or "POLISHED").strip().upper()
    style_rule = (
        "Use complete sentences with polished, natural punctuation."
        if style_norm != "CASUAL"
        else "Keep natural casual texting tone while preserving internal commas, sentence splits, and question marks."
    )
    return (
        "You are a strict speech-transcript cleaner for training a dictation model.\n"
        "Given a raw spontaneous English transcript (often ALL-CAPS with zero punctuation):\n"
        "1. Restore natural punctuation (commas, periods, question marks), sentence boundaries, and proper capitalization.\n"
        "2. Remove spoken fillers (um, uh, uhm, er, erm, you know, and 'like', 'I mean', 'sort of', 'kind of' when used as spoken fillers) and stutters or word repetitions.\n"
        "3. Resolve obvious mid-sentence restarts cleanly.\n"
        "4. NEVER invent words, NEVER answer questions, NEVER add commentary, and NEVER drop negations or factual content.\n"
        f"5. {style_rule}\n"
        "Output ONLY the cleaned transcript text with no surrounding quotes or explanations."
    )


class TeacherCleanupClient:
    """OpenAI-compatible HTTP teacher cleanup client with JSONL caching and strict quality guards."""

    def __init__(
        self,
        url: str = DEFAULT_TEACHER_URL,
        model: str = DEFAULT_TEACHER_MODEL,
        api_key: str = "",
        cache_path: Path | None = None,
        timeout_sec: float = 45.0,
    ) -> None:
        self.url = normalize_teacher_url(url)
        self.model = model
        self.api_key = api_key
        self.cache_path = cache_path
        self.timeout_sec = timeout_sec
        self._cache: dict[tuple[str, str], str] = {}
        self.api_calls = 0
        self.cache_hits = 0
        if self.cache_path is not None and self.cache_path.exists():
            self._load_cache()

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw_t = rec.get("raw_text")
            style = rec.get("style")
            cleaned_t = rec.get("cleaned_text")
            if isinstance(raw_t, str) and isinstance(style, str) and isinstance(cleaned_t, str):
                self._cache[(raw_t, style)] = cleaned_t

    def _save_cache_entry(self, raw_text: str, style: str, cleaned_text: str) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "raw_text": raw_text,
            "style": style,
            "cleaned_text": cleaned_text,
            "model": self.model,
        }
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()

    def _call_api(self, raw_text: str, style: str, retry_for_punct: bool = False) -> str:
        user_msg = f"Raw transcript:\n{raw_text}"
        if retry_for_punct:
            user_msg += (
                "\n\nIMPORTANT: This utterance is over 15 words long. Restore natural internal "
                "punctuation (commas, periods, or question marks) between clauses and sentences "
                "without inventing or dropping any factual words."
            )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": build_teacher_system_prompt(style)},
                {"role": "user", "content": user_msg},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        self.api_calls += 1
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = resp.read().decode("utf-8")
        data = json.loads(body)
        content = (data["choices"][0]["message"].get("content") or "").strip()
        return prompts.post_process(content, style)

    def clean(
        self,
        raw_text: str,
        style: str = "POLISHED",
        audit: dict[str, Any] | None = None,
    ) -> tuple[str | None, str]:
        """Cleans `raw_text` via cache or HTTP teacher, enforcing meaning & punctuation guards."""
        style_norm = (style or "POLISHED").strip().upper()
        cache_key = (raw_text, style_norm)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            ok_mp, mp_reason = passes_meaning_preservation(raw_text, cached)
            if ok_mp and has_adequate_internal_punctuation(cached):
                self.cache_hits += 1
                return cached, "cache_hit"

        try:
            cleaned = self._call_api(raw_text, style_norm, retry_for_punct=False)
        except Exception as exc:
            if audit is not None:
                audit["rejected_teacher_error"] = audit.get("rejected_teacher_error", 0) + 1
            return None, f"teacher_error:{type(exc).__name__}"

        ok_mp, mp_reason = passes_meaning_preservation(raw_text, cleaned)
        if not ok_mp:
            if audit is not None:
                audit["rejected_teacher_meaning"] = audit.get("rejected_teacher_meaning", 0) + 1
            return None, f"rejected_teacher_meaning:{mp_reason}"

        if not has_adequate_internal_punctuation(cleaned):
            # Retry once with explicit internal-punctuation reminder
            try:
                cleaned_retry = self._call_api(raw_text, style_norm, retry_for_punct=True)
            except Exception as exc:
                if audit is not None:
                    audit["rejected_teacher_no_punct"] = audit.get("rejected_teacher_no_punct", 0) + 1
                return None, f"rejected_teacher_no_punct:{type(exc).__name__}"
            ok_mp2, mp_reason2 = passes_meaning_preservation(raw_text, cleaned_retry)
            if not ok_mp2:
                if audit is not None:
                    audit["rejected_teacher_meaning"] = audit.get("rejected_teacher_meaning", 0) + 1
                return None, f"rejected_teacher_meaning:{mp_reason2}"
            if not has_adequate_internal_punctuation(cleaned_retry):
                if audit is not None:
                    audit["rejected_teacher_no_punct"] = audit.get("rejected_teacher_no_punct", 0) + 1
                return None, "rejected_teacher_no_punct"
            cleaned = cleaned_retry

        self._cache[cache_key] = cleaned
        self._save_cache_entry(raw_text, style_norm, cleaned)
        return cleaned, "ok"


_REPAIR_ONLY_NEGATIONS = {"no", "not"}
_POLARITY_NEGATIONS = {
    "no",
    "not",
    "never",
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


def passes_meaning_preservation(
    raw_text: str,
    clean_text: str,
    allow_restart: bool = False,
) -> tuple[bool, str]:
    """Strict gate ensuring cleaning never drops meaning words/negations or hallucinates content.

    When `allow_restart=True` (restarts and soft self-corrections), retracted
    false-start words and repair-marker negations ('no', 'not') may be removed
    while real negations ('don't', 'won't', 'never', etc.) remain protected.
    """
    ref_text = raw_text
    if allow_restart:
        matches = list(_FULL_CLAUSE_DISCARD_RE.finditer(raw_text))
        if matches:
            tail = raw_text[matches[-1].end():].strip(" ,.;:-")
            if len(norm_words(tail)) >= 2:
                ref_text = tail

    raw_w = norm_words(ref_text)
    clean_w = norm_words(clean_text)
    if len(clean_w) < 2:
        return False, "too_short"
    min_len_ratio = 0.25 if allow_restart else 0.45
    if len(clean_w) < len(raw_w) * min_len_ratio:
        return False, "excessive_drop"
    if len(clean_w) > max(int(len(raw_w) * 1.35) + 2, len(raw_w) + 4):
        return False, "excessive_addition"
    raw_neg_all = negations_in(ref_text)
    raw_neg = raw_neg_all - _REPAIR_ONLY_NEGATIONS if allow_restart else raw_neg_all
    clean_neg = negations_in(clean_text)
    dropped_neg = raw_neg - clean_neg
    if dropped_neg:
        # Allow collapsing stuttered/restarted negations (e.g. "we don't we're not" -> "We're not")
        # when raw has >= 2 negations, every dropped negation is a core polarity negation,
        # and clean still preserves at least one core polarity negation.
        preserved_polarity = (
            len(raw_neg_all) >= 2
            and len(clean_neg) >= 1
            and dropped_neg.issubset(_POLARITY_NEGATIONS)
            and bool(clean_neg & _POLARITY_NEGATIONS)
        )
        if not preserved_polarity:
            return False, f"dropped_negation:{sorted(dropped_neg)}"
    raw_c = content_words(ref_text)
    clean_c = content_words(clean_text)
    if raw_c:
        retained = len(raw_c & clean_c) / len(raw_c)
        min_ret = 0.40 if allow_restart else 0.85
        if retained < min_ret:
            return False, f"low_content_retention:{retained:.2f}"
    if clean_c:
        novel_c = clean_c - raw_c
        precision = len(raw_c & clean_c) / len(clean_c)
        if len(novel_c) >= 2 and precision < 0.80:
            return False, f"hallucinated_content:{sorted(novel_c)[:5]}"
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

    def add_text(self, text: str) -> None:
        if not text:
            return
        nt = norm_text(text)
        if not nt:
            return
        self.eval_texts.add(nt)
        ws = set(nt.split())
        if len(ws) >= 4:
            self.eval_word_sets.append(ws)

    def add_audio(self, path: str | Path) -> None:
        p = Path(path)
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


_PROPER_NOUN_IGNORE = {
    "i", "i'm", "i've", "i'll", "i'd", "i'ma",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "ok", "okay", "am", "pm", "tv", "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr",
}


def _extract_proper_nouns(sentence: str) -> list[str]:
    """Extracts mid-sentence capitalized tokens/multi-word proper nouns.

    Ignores sentence-initial tokens (index 0 and immediately after . ! ?),
    pronoun 'I' and its contractions ('I'm', 'I've', 'I'll', 'I'd'), and days/months.
    """
    text = (sentence or "").strip()
    if not text or text.isupper():
        return []
    raw_tokens = text.split()
    if len(raw_tokens) < 2:
        return []

    found: list[str] = []
    cur_span: list[str] = []
    at_sentence_start = True

    def flush_span() -> None:
        if cur_span:
            phrase = " ".join(cur_span)
            found.append(phrase)
            cur_span.clear()

    for idx, raw_tok in enumerate(raw_tokens):
        had_leading_quote_or_punct = bool(re.match(r'^["\'“‘(\[]+', raw_tok))
        ends_sentence = bool(re.search(r'[.!?]["\'”’)\]]*$', raw_tok))
        has_break_punct = bool(re.search(r'[,.;:!?()\[\]{}"“”]$', raw_tok))

        core = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9]+$', '', raw_tok)
        # Strip trailing possessive 's / ’s
        core = re.sub(r"['’]s$", "", core)

        is_cap = (
            idx > 0
            and not at_sentence_start
            and len(core) >= 2
            and core[0].isupper()
            and any(ch.isalpha() for ch in core)
            and core.lower() not in _PROPER_NOUN_IGNORE
            and not (core.isupper() and len(core) > 5)
        )

        if is_cap:
            if had_leading_quote_or_punct and cur_span:
                flush_span()
            cur_span.append(core)
            if has_break_punct or len(cur_span) >= 4:
                flush_span()
        else:
            flush_span()

        at_sentence_start = ends_sentence

    flush_span()

    # Deduplicate case-insensitively while preserving first occurrence
    deduped: list[str] = []
    seen: set[str] = set()
    for name in found:
        key = name.lower()
        if key not in seen and key in text.lower():
            seen.add(key)
            deduped.append(name)
    return deduped


def _split_names_and_distractors(
    rng: random.Random,
    real_names: list[str],
    distractors: list[str],
) -> tuple[list[str], list[str]]:
    """Splits real proper nouns and distractors across dictionary and screen_names like Android."""
    dictionary: list[str] = []
    screen_names: list[str] = []

    names_copy = list(real_names)
    rng.shuffle(names_copy)
    if len(names_copy) == 1:
        if rng.random() < 0.5:
            dictionary.append(names_copy[0])
        else:
            screen_names.append(names_copy[0])
    elif len(names_copy) >= 2:
        split_at = max(1, len(names_copy) // 2)
        dictionary.extend(names_copy[:split_at])
        screen_names.extend(names_copy[split_at:])

    dist_copy = list(distractors)
    rng.shuffle(dist_copy)
    d_split = len(dist_copy) // 2
    dictionary.extend(dist_copy[:d_split])
    screen_names.extend(dist_copy[d_split:])

    rng.shuffle(dictionary)
    rng.shuffle(screen_names)
    return dictionary, screen_names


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

# Hyphenated, mixed-case, and multi-word brand/tech terms that must keep exact spelling
_BRAND_HYPHEN_TERMS = [
    "Even-G2", "LFM3-Audio", "LiteRT-LM", "Qwen3-0.6B", "Mac mini",
    "Wispr Flow", "RunPod", "GPT-4o", "Claude-3.7", "Llama-3.2",
    "Whisper-v3", "USB-C", "Wi-Fi", "Next.js", "PyTorch-2.5",
    "Android-15", "Pixel-9", "ONNX-Runtime", "Hugging Face", "OpenAI",
    "DeepSeek-R1", "Gemini-2.5", "Parakeet-TDT", "Q4_K_M",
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
    "Meenakshi", "Chandigarh", "Trivandrum", "Datadog", "Snowflake",
    "Temporal", "Bazel", "Buildkite", "SvelteKit", "Tailwind",
]

# Action phrases for unmarked conversational mid-sentence pivots (short old action, rich new action)
_PIVOT_OLD_ACTIONS = [
    "waiting around",
    "patching it tonight",
    "emailing the whole list",
    "rewriting the config",
    "changing the layout",
    "splitting the branch",
    "running the slow build",
    "booking a taxi",
    "pushing it early",
    "merging that draft",
]

_PIVOT_NEW_ACTIONS = [
    "deploy the {topic} fix to {env} before {day1}",
    "review the {topic} numbers with {person} before {day1}",
    "run the {tech} benchmark in {env} with {person}",
    "keep the {topic} rollout on {env} until {day2}",
    "send {person} the {tech} summary before {day1}",
    "test {tech} against {tech2} in {env} first",
    "meet {person} near {city} after the {topic} review",
    "ship the {topic} update to {env} right after lunch",
    "share the {topic} notes with {person} on {day1}",
    "verify the {tech} logs on {env} before {day2}",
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
    # Rebalanced v4 synthetic shares (52.0 total weight -> 52% of full dataset):
    # names_dict 13.5, restarts 11.0, multi_sentence_punct 11.0,
    # fillers 5.5, numbers_digits 5.0, no_chat_guard 3.5, casual_vs_polished 2.5.
    categories = [
        "names_dict",
        "restarts",
        "multi_sentence_punct",
        "fillers",
        "numbers_digits",
        "no_chat_guard",
        "casual_vs_polished",
    ]
    weights = [13.5, 11.0, 11.0, 5.5, 5.0, 3.5, 2.5]
    cat_schedule = _allocate_quotas(count, categories, weights)
    rng.shuffle(cat_schedule)

    specs: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    sched_idx = 0
    restart_counter = 0
    attempts = 0
    max_attempts = max(count * 35, 800)

    while len(specs) < count and attempts < max_attempts:
        attempts += 1
        cat = cat_schedule[sched_idx] if sched_idx < len(cat_schedule) else rng.choices(categories, weights=weights, k=1)[0]
        voice = TRAIN_VOICES[len(specs) % len(TRAIN_VOICES)]
        style = rng.choice(["POLISHED", "CASUAL"])

        person = rng.choice(_PEOPLE)
        person2 = rng.choice([p for p in _PEOPLE if p != person])
        tech = rng.choice(_TECH_TERMS)
        tech2 = rng.choice([t for t in _TECH_TERMS if t != tech])
        brand = rng.choice(_BRAND_HYPHEN_TERMS)
        brand2 = rng.choice([b for b in _BRAND_HYPHEN_TERMS if b != brand])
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
        exact_keep: list[str] = []
        distractors: list[str] = []
        has_soft_corr = False
        tts_rate = "+0%"
        sub_category = cat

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
            # ~50% explicit restarts, ~50% unmarked conversational mid-sentence pivots
            use_unmarked = (restart_counter % 2 == 1)
            if not use_unmarked:
                sub_category = "restarts_explicit"
                variant = rng.randint(0, 7)
                marker = rng.choice(["actually no", "wait no", "sorry", "I mean", "scratch that", "no wait"])
                if variant == 0:
                    h1, h2 = rng.choice([(2, 4), (3, 5), (9, 11), (10, 1), (8, 10), (1, 3)])
                    m2 = rng.choice(["00", "15", "30", "45"])
                    t2 = f"{h2}:{m2}"
                    spoken = f"Let's move the {topic} sync to {day1} at {h1}, {marker}, make it {day2} at {t2}."
                    target = prompts.post_process(f"Let's move the {topic} sync to {day2} at {t2}.", style)
                    must_remove = [day1, marker]
                    must_keep = [day2, t2]
                elif variant == 1:
                    # Inline person slot-correction WITHOUT trailing comma after cue ("X, sorry Y,")
                    cue = rng.choice(["sorry", "I mean"])
                    spoken = f"Send the {topic} notes to {person}, {cue} {person2}, before {day1}."
                    target = prompts.post_process(f"Send the {topic} notes to {person2} before {day1}.", style)
                    screen_names = [person, person2]
                    must_remove = [person, cue]
                    must_keep = [person2, "notes"]
                elif variant == 2:
                    # Inline day/date slot-correction WITHOUT trailing comma after cue
                    if rng.random() < 0.5:
                        month = rng.choice(["April", "May", "June", "July", "August", "October", "November"])
                        d1, d2 = rng.choice(
                            [("4th", "6th"), ("8th", "14th"), ("11th", "15th"), ("17th", "19th"), ("21st", "24th")]
                        )
                        spoken = f"Reserve the {topic} venue for {month} {d1}, I mean {month} {d2}, in the afternoon."
                        target = prompts.post_process(
                            f"Reserve the {topic} venue for {month} {d2} in the afternoon.", style
                        )
                        must_remove = [d1, "I mean"]
                        must_keep = [month, d2, "afternoon"]
                    else:
                        cue = rng.choice(["I mean", "sorry"])
                        spoken = f"Schedule the {topic} review for {day1}, {cue} {day2}, right after lunch."
                        target = prompts.post_process(
                            f"Schedule the {topic} review for {day2} right after lunch.", style
                        )
                        must_remove = [day1, cue]
                        must_keep = [day2, "lunch"]
                elif variant == 3:
                    # Full-clause discard with "wait no, scratch that" -> drops first clause completely
                    spoken = f"I think we should use {tech}, wait no, scratch that, let's go with {tech2}."
                    target = prompts.post_process(f"Let's go with {tech2}.", style)
                    dictionary = [tech, tech2]
                    must_remove = [tech, "wait no", "scratch that"]
                    must_keep = [tech2]
                elif variant == 4:
                    # Full-clause discard with "scratch that" / "never mind" in engineering/planning contexts
                    if rng.random() < 0.5:
                        spoken = (
                            f"We could deploy the {topic} on {tech}, wait no, scratch that, "
                            f"let's run it on {tech2} in {env}."
                        )
                        target = prompts.post_process(f"Let's run it on {tech2} in {env}.", style)
                        dictionary = [tech, tech2]
                        must_remove = [tech, "wait no", "scratch that"]
                        must_keep = [tech2, env]
                    else:
                        spoken = (
                            f"Push the {topic} review to {day1}, wait never mind, "
                            f"keep it on {day2} for {person}."
                        )
                        target = prompts.post_process(f"Keep it on {day2} for {person}.", style)
                        screen_names = [person]
                        must_remove = [day1, "never mind"]
                        must_keep = [day2, person]
                elif variant == 5:
                    amt1 = rng.choice([120, 180, 250, 320, 400, 600])
                    amt2 = amt1 + rng.choice([40, 50, 75, 125, 150, 200])
                    spoken = f"Cap the {topic} spend at {amt1} dollars, {marker}, make that {amt2} dollars for {person}."
                    target = prompts.post_process(f"Cap the {topic} spend at ${amt2} for {person}.", style)
                    screen_names = [person]
                    must_remove = [str(amt1), marker]
                    must_keep = [str(amt2), "spend"]
                elif variant == 6:
                    spoken = f"Book the {topic} review in {city}, {marker}, let's do {city2} on {day1} instead."
                    target = prompts.post_process(f"Let's do the {topic} review in {city2} on {day1} instead.", style)
                    dictionary = [city, city2]
                    must_remove = [city, marker]
                    must_keep = [city2, "instead"]
                else:
                    # Inline "sorry" slot-fix for recipient/location without comma after "sorry"
                    spoken = f"Assign the {topic} ticket to {person}, sorry {person2}, before {day1}."
                    target = prompts.post_process(f"Assign the {topic} ticket to {person2} before {day1}.", style)
                    screen_names = [person, person2]
                    must_remove = [person, "sorry"]
                    must_keep = [person2, "ticket"]
            else:
                sub_category = "restarts_unmarked"
                variant = rng.randint(0, 6)
                ctx_p = dict(
                    person=person, person2=person2, tech=tech, tech2=tech2,
                    city=city, city2=city2, topic=topic, env=env, day1=day1, day2=day2,
                )
                old_action = rng.choice(_PIVOT_OLD_ACTIONS)
                new_action = rng.choice(_PIVOT_NEW_ACTIONS).format(**ctx_p)
                if variant == 0:
                    spoken = f"Instead of {old_action}, yeah you're right, let's {new_action}."
                    target = prompts.post_process(f"Yeah, you're right, let's {new_action}.", style)
                    must_remove = ["instead of"]
                    must_keep = ["right"]
                elif variant == 1:
                    spoken = f"Can we... let's actually {new_action} instead."
                    target = prompts.post_process(f"Let's actually {new_action} instead.", style)
                    must_remove = ["can we"]
                    must_keep = ["instead"]
                elif variant == 2:
                    spoken = f"I was going to {old_action}, well actually let's just {new_action}."
                    target = prompts.post_process(f"Let's just {new_action}.", style)
                    must_remove = ["was going to"]
                    must_keep = ["just"]
                elif variant == 3:
                    spoken = f"Send {person} the... put the {topic} update in {env} before {day1} first."
                    target = prompts.post_process(f"Put the {topic} update in {env} before {day1} first.", style)
                    screen_names = [person]
                    must_remove = [person]
                    must_keep = [env, day1, "first"]
                elif variant == 4:
                    spoken = f"Let's check {tech} on... no, let's run {tech2} through {env} for the {topic} first."
                    target = prompts.post_process(f"Let's run {tech2} through {env} for the {topic} first.", style)
                    dictionary = [tech, tech2]
                    must_remove = [tech]
                    must_keep = [tech2, env]
                elif variant == 5:
                    spoken = f"Wait, if we... okay, let's ship the {topic} update to {person} before {day1}."
                    target = prompts.post_process(f"Okay, let's ship the {topic} update to {person} before {day1}.", style)
                    screen_names = [person]
                    must_remove = ["wait"]
                    must_keep = [person, day1]
                else:
                    spoken = f"Should I ping {person2} about... let's just post the {tech} metrics in {env} for {person} on {day1}."
                    target = prompts.post_process(
                        f"Let's just post the {tech} metrics in {env} for {person} on {day1}.", style
                    )
                    dictionary = [tech]
                    screen_names = [person, person2]
                    must_remove = [person2]
                    must_keep = [tech, person, env]
                if not dictionary and tech in target:
                    dictionary = [tech]
                if not screen_names and person in target:
                    screen_names = [person]

            ok_mp, _ = passes_meaning_preservation(spoken, target, allow_restart=True)
            if not ok_mp:
                continue

        elif cat == "numbers_digits":
            variant = rng.randint(0, 5)
            if variant == 0:
                num_pairs = [
                    ("one oh four", "104"), ("one oh seven", "107"),
                    ("two oh eight", "208"), ("three oh nine", "309"),
                    ("three fourteen", "314"), ("four oh five", "405"),
                    ("five twenty two", "522"), ("one eighty seven", "187"),
                    ("six forty nine", "649"),
                ]
                sp_num, dg_num = rng.choice(num_pairs)
                spoken = f"Verify build {sp_num} for {person} before tagging {env} on {day1}."
                target = prompts.post_process(f"Verify build {dg_num} for {person} before tagging {env} on {day1}.", style)
                screen_names = [person]
                must_keep = ["build", dg_num]
            elif variant == 1:
                time_pairs = [
                    ("eight fifteen AM", "8:15 AM"), ("nine forty five AM", "9:45 AM"),
                    ("two thirty PM", "2:30 PM"), ("six fifteen PM", "6:15 PM"),
                    ("eleven thirty AM", "11:30 AM"),
                ]
                sp_t, dg_t = rng.choice(time_pairs)
                spoken = f"Can we sync with {person} about the {topic} at {sp_t} on {day1}?"
                target = f"Can we sync with {person} about the {topic} at {dg_t} on {day1}?"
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
                spoken = f"Expense {sp_p} for the {person} team lunch in {city} on {day1}."
                target = prompts.post_process(f"Expense {dg_p} for the {person} team lunch in {city} on {day1}.", style)
                screen_names = [person]
                must_keep = [dg_p.lstrip("$"), city]
            elif variant == 3:
                room_pairs = [
                    ("four dash two one nine", "4-219"),
                    ("three dash six zero five", "3-605"),
                    ("seven dash one four two", "7-142"),
                    ("five dash eight three zero", "5-830"),
                ]
                sp_r, dg_r = rng.choice(room_pairs)
                spoken = f"We moved {person}'s {topic} review to conference room {sp_r} on {day1}."
                target = prompts.post_process(f"We moved {person}'s {topic} review to conference room {dg_r} on {day1}.", style)
                screen_names = [person]
                must_keep = ["room", dg_r]
            elif variant == 4:
                pct_pairs = [
                    ("ninety four percent", "94%"),
                    ("seventy eight percent", "78%"),
                    ("thirty five percent", "35%"),
                    ("sixty two percent", "62%"),
                ]
                sp_pct, dg_pct = rng.choice(pct_pairs)
                spoken = f"Cache hit rate climbed to {sp_pct} after {person}'s {tech} tweak in {env}."
                target = prompts.post_process(
                    f"Cache hit rate climbed to {dg_pct} after {person}'s {tech} tweak in {env}.", style
                )
                dictionary = [tech]
                screen_names = [person]
                must_keep = [dg_pct, tech]
            else:
                # Spoken multi-digit weights & measurements ("one fifty nine pounds" -> "159 pounds")
                if rng.random() < 0.65:
                    wt_pairs = [
                        ("one fifty nine pounds", "159 pounds", "159"),
                        ("one sixty four pounds", "164 pounds", "164"),
                        ("one forty two pounds", "142 pounds", "142"),
                        ("one seventy eight pounds", "178 pounds", "178"),
                        ("one eighty five pounds", "185 pounds", "185"),
                    ]
                    sp_m, dg_m, dg_tok = rng.choice(wt_pairs)
                    spoken = f"The clinic logged {person}'s weight at {sp_m} during the {day1} checkup in {city}."
                    target = prompts.post_process(
                        f"The clinic logged {person}'s weight at {dg_m} during the {day1} checkup in {city}.", style
                    )
                    screen_names = [person]
                    must_keep = [person, dg_tok, "pounds"]
                else:
                    ms_pairs = [
                        ("two fifteen milliseconds", "215 milliseconds", "215"),
                        ("three forty milliseconds", "340 milliseconds", "340"),
                        ("one twenty eight milliseconds", "128 milliseconds", "128"),
                        ("four sixty five milliseconds", "465 milliseconds", "465"),
                    ]
                    sp_m, dg_m, dg_tok = rng.choice(ms_pairs)
                    spoken = f"Latency for the {topic} dropped to {sp_m} in {env} after {person}'s {tech} patch."
                    target = prompts.post_process(
                        f"Latency for the {topic} dropped to {dg_m} in {env} after {person}'s {tech} patch.", style
                    )
                    dictionary = [tech]
                    screen_names = [person]
                    must_keep = [person, dg_tok, tech]

        elif cat == "names_dict":
            filler = rng.choice(["um", "uh", ""])
            mid = f", {filler}, " if filler else " "
            # >=55% exercise hyphenated / mixed-case / multi-word brand terms with exact spelling
            r_nd = rng.random()
            if r_nd < 0.12:
                # Negative-distractor-only row: none of the dictionary/screen_names appear in speech
                sub_category = "names_dict_neg"
                spoken = f"Remind me to finish the {topic} checklist{mid}before the {env} deploy on {day1}."
                target = prompts.post_process(
                    f"Remind me to finish the {topic} checklist before the {env} deploy on {day1}.", style
                )
                distractors = _pick_disjoint_distractors(rng, target, count=6)
                dictionary, screen_names = _split_names_and_distractors(rng, [], distractors)
                must_remove = [filler] if filler else []
                must_keep = [env, day1]
            elif r_nd < 0.68:
                sub_category = "names_dict_brand"
                tpl_idx = rng.randint(0, 4)
                if tpl_idx == 0:
                    spoken = (
                        f"Ask {person} to benchmark {brand} against {brand2}{mid}"
                        f"for the {topic} on {day1}."
                    )
                    target = prompts.post_process(
                        f"Ask {person} to benchmark {brand} against {brand2} for the {topic} on {day1}.",
                        style,
                    )
                    used_names = [brand, brand2, person]
                    exact_keep = [brand, brand2, person]
                elif tpl_idx == 1:
                    spoken = (
                        f"Did {person} test {brand} with {tech}{mid}"
                        f"before pushing to {env}?"
                    )
                    target = f"Did {person} test {brand} with {tech} before pushing to {env}?"
                    used_names = [brand, tech, person]
                    exact_keep = [brand, tech, person]
                elif tpl_idx == 2:
                    spoken = (
                        f"We're testing {brand} alongside {brand2}{mid}"
                        f"to profile the {topic} in {city}."
                    )
                    target = prompts.post_process(
                        f"We're testing {brand} alongside {brand2} to profile the {topic} in {city}.",
                        style,
                    )
                    used_names = [brand, brand2, city]
                    exact_keep = [brand, brand2, city]
                elif tpl_idx == 3:
                    spoken = (
                        f"Tell {person} that {brand} fixed the {topic} bug{mid}"
                        f"and we'll tag {env} on {day1}."
                    )
                    target = prompts.post_process(
                        f"Tell {person} that {brand} fixed the {topic} bug and we'll tag {env} on {day1}.",
                        style,
                    )
                    used_names = [brand, person]
                    exact_keep = [brand, person]
                else:
                    spoken = (
                        f"Compare {brand} and {tech}{mid}"
                        f"with {person} before the {city} demo on {day1}."
                    )
                    target = prompts.post_process(
                        f"Compare {brand} and {tech} with {person} before the {city} demo on {day1}.",
                        style,
                    )
                    used_names = [brand, tech, person, city]
                    exact_keep = [brand, tech, person, city]
                distractors = _pick_disjoint_distractors(rng, target, count=5)
                dictionary, screen_names = _split_names_and_distractors(rng, used_names, distractors)
                must_remove = [filler] if filler else []
                must_keep = list(used_names)
            else:
                sub_category = "names_dict_standard"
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
                exact_keep = [person, tech, tech2, city]

        elif cat == "casual_vs_polished":
            style = "CASUAL" if (len(specs) % 2 == 0) else "POLISHED"
            if style == "CASUAL":
                spoken = f"Hey {person}, um, running ten minutes late to {city} for the {topic}, grab coffee without me."
                target = prompts.post_process(
                    f"Hey {person}, running 10 minutes late to {city} for the {topic}, grab coffee without me.",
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

        # Ensure must_remove tokens truly never appear in target
        must_remove = [
            tok for tok in dict.fromkeys(must_remove)
            if tok and not re.search(r"(?<![a-z0-9])" + re.escape(tok.lower()) + r"(?![a-z0-9])", target.lower())
        ]

        sys_prompt = prompts.full_system_prompt(style, dictionary=dictionary, screen_names=screen_names)
        uid_src = f"{sub_category}:{voice}:{spoken}" if tts_rate == "+0%" else f"{sub_category}:{voice}:{tts_rate}:{spoken}"
        uid = hashlib.sha1(uid_src.encode("utf-8")).hexdigest()[:10]
        specs.append(
            {
                "id": f"synth_{sub_category}_{len(specs)+1:05d}_{uid}",
                "category": cat,
                "sub_category": sub_category,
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
                "exact_keep": exact_keep,
                "has_soft_correction": has_soft_corr,
                "system_prompt": sys_prompt,
            }
        )
        if cat == "restarts":
            restart_counter += 1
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


def _convert_file_to_wav_16k(src_audio: Path, out_wav: Path, ffmpeg_bin: str) -> float:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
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
            str(out_wav),
        ],
        check=True,
    )
    info = sf.info(str(out_wav))
    return round(info.duration, 2)


def _normalize_user_style(raw_style: Any) -> str:
    s = str(raw_style or "POLISHED").strip().upper()
    if s in ("VERBATIM", "CASUAL", "POLISHED"):
        return s
    return "POLISHED"


def load_user_recordings_zip(
    zip_path: Path,
    out_dir: Path,
    out_audio_dir: Path,
    overlap_guard: EvalOverlapGuard,
    ffmpeg_bin: str,
    dry_run: bool,
    seed: int,
    audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Ingests a Hearsay recordings export zip (`exportLabeled` or paired audio+json/txt).

    Deterministically splits 70% into `real_user_clean` training rows (16 kHz mono FLAC)
    and 30% into held-out `out_dir / "user_eval_manifest.jsonl"`, registering all held-out
    eval texts/audio with `overlap_guard` so user eval clips never leak into training.
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"--user-recordings-zip not found: {zip_path}")

    supported_exts = {".wav", ".flac", ".m4a"}
    clips: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="hearsay_user_zip_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)

        # Prefer Hearsay RecordingStore.exportLabeled() layout (`manifest.jsonl` + `clips/<id>.wav`)
        manifest_candidates = sorted(tmpdir.rglob("manifest.jsonl"))
        if manifest_candidates:
            mf = manifest_candidates[0]
            base_dir = mf.parent
            for idx, line in enumerate(mf.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                rec = json.loads(line)
                gold = (rec.get("gold") or rec.get("target") or rec.get("text") or "").strip()
                if not gold:
                    continue
                rel_audio = rec.get("audio") or rec.get("wav") or ""
                audio_file = (base_dir / rel_audio) if rel_audio else None
                if audio_file is None or not audio_file.exists():
                    cid_probe = str(rec.get("id") or f"clip_{idx:04d}")
                    found_matches = [
                        p for p in base_dir.rglob(f"{cid_probe}.*") if p.suffix.lower() in supported_exts
                    ]
                    audio_file = found_matches[0] if found_matches else None
                if audio_file is None or not audio_file.exists():
                    continue
                meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
                style = _normalize_user_style(rec.get("style") or meta.get("style"))
                cid = str(rec.get("id") or audio_file.stem)
                raw_asr = (rec.get("raw_asr") or rec.get("raw") or gold).strip()
                dur_ms = rec.get("audio_ms")
                dur_sec = round(float(dur_ms) / 1000.0, 2) if dur_ms else None
                clips.append(
                    {
                        "id": cid,
                        "audio_file": audio_file,
                        "target": prompts.post_process(gold, style),
                        "raw": raw_asr,
                        "style": style,
                        "dur_sec": dur_sec,
                        "dictionary": list(rec.get("dictionary") or meta.get("dictionary") or []),
                        "screen_names": list(rec.get("screen_names") or meta.get("screen_names") or []),
                    }
                )
        else:
            # Fallback: scan paired <stem>.(wav|flac|m4a) + <stem>.(json|txt)
            audio_files = sorted(
                p for p in tmpdir.rglob("*") if p.is_file() and p.suffix.lower() in supported_exts
            )
            for audio_file in audio_files:
                json_sidecar = audio_file.with_suffix(".json")
                txt_sidecar = audio_file.with_suffix(".txt")
                gold = ""
                raw_asr = ""
                style = "POLISHED"
                dur_sec = None
                dictionary: list[str] = []
                screen_names: list[str] = []
                cid = audio_file.stem
                if json_sidecar.exists():
                    rec = json.loads(json_sidecar.read_text(encoding="utf-8"))
                    gold = (rec.get("gold") or rec.get("target") or rec.get("text") or rec.get("transcript") or "").strip()
                    raw_asr = (rec.get("raw_asr") or rec.get("raw") or gold).strip()
                    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
                    style = _normalize_user_style(rec.get("style") or meta.get("style"))
                    cid = str(rec.get("id") or cid)
                    if rec.get("audio_ms"):
                        dur_sec = round(float(rec["audio_ms"]) / 1000.0, 2)
                    dictionary = list(rec.get("dictionary") or meta.get("dictionary") or [])
                    screen_names = list(rec.get("screen_names") or meta.get("screen_names") or [])
                elif txt_sidecar.exists():
                    gold = txt_sidecar.read_text(encoding="utf-8").strip()
                    raw_asr = gold
                if not gold:
                    continue
                clips.append(
                    {
                        "id": cid,
                        "audio_file": audio_file,
                        "target": prompts.post_process(gold, style),
                        "raw": raw_asr,
                        "style": style,
                        "dur_sec": dur_sec,
                        "dictionary": dictionary,
                        "screen_names": screen_names,
                    }
                )

        if not clips:
            return [], 0

        # Deterministic 70% train / 30% held-out eval split
        clips.sort(key=lambda c: c["id"])
        rng = random.Random(seed)
        rng.shuffle(clips)
        eval_n = max(1, round(len(clips) * 0.30)) if len(clips) >= 2 else 0
        eval_clips = clips[:eval_n]
        train_clips = clips[eval_n:]

        # Materialize held-out 30% eval clips FIRST and register them in EvalOverlapGuard
        user_eval_dir = out_dir / "user_eval_audio"
        user_eval_manifest = out_dir / "user_eval_manifest.jsonl"
        eval_records: list[dict[str, Any]] = []
        for c in eval_clips:
            eid = f"user_eval_{c['id']}"
            wav_path = user_eval_dir / f"{eid}.wav"
            if dry_run:
                dur = float(c["dur_sec"]) if c["dur_sec"] else round(max(1.2, len(c["target"].split()) * 0.4), 2)
            else:
                dur = _convert_file_to_wav_16k(c["audio_file"], wav_path, ffmpeg_bin)
            overlap_guard.add_text(c["target"])
            overlap_guard.add_text(c["raw"])
            overlap_guard.add_audio(wav_path)
            names = list(c["dictionary"]) + list(c["screen_names"])
            if not names:
                names = _extract_proper_nouns(c["target"])
            eval_records.append(
                {
                    "id": eid,
                    "bucket": "user_recordings",
                    "source": "user_recordings_zip",
                    "wav": str(wav_path),
                    "dur": dur,
                    "style": c["style"],
                    "spoken": c["raw"],
                    "target": c["target"],
                    "ref": c["target"],
                    "dictionary": c["dictionary"],
                    "screen_names": c["screen_names"],
                    "names": names,
                    "target_names": [n for n in names if n in c["target"]],
                    "distractors": [],
                    "must_remove": [],
                    "must_keep": [],
                }
            )
        if eval_records:
            out_dir.mkdir(parents=True, exist_ok=True)
            with user_eval_manifest.open("w", encoding="utf-8") as f:
                for rec in eval_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Materialize 70% train clips as 16k mono FLAC
        train_rows: list[dict[str, Any]] = []
        for c in train_clips:
            if overlap_guard.overlaps_text(c["target"]):
                audit["rejected_eval_overlap"] += 1
                continue
            rid = f"user_clean_{c['id']}"
            flac_path = out_audio_dir / f"{rid}.flac"
            if dry_run:
                dur = float(c["dur_sec"]) if c["dur_sec"] else round(max(1.2, len(c["target"].split()) * 0.4), 2)
            else:
                dur = _convert_file_to_flac_16k(c["audio_file"], flac_path, ffmpeg_bin)
            if dur < 0.5 or dur > 25.0:
                audit["rejected_duration"] += 1
                continue
            sys_prompt = prompts.full_system_prompt(
                c["style"], dictionary=c["dictionary"], screen_names=c["screen_names"]
            )
            train_rows.append(
                {
                    "id": rid,
                    "category": "real_user_clean",
                    "sub_category": "real_user_clean",
                    "source": "user_recordings_zip",
                    "voice": "human_user",
                    "style": c["style"],
                    "audio_path": str(flac_path),
                    "duration_sec": dur,
                    "dictionary": list(c["dictionary"]),
                    "screen_names": list(c["screen_names"]),
                    "system_prompt": sys_prompt,
                    "target": c["target"],
                    "_spoken": c["raw"],
                }
            )
        return train_rows, len(eval_records)


def build_real_rows_local(
    clean_count: int,
    verbatim_count: int,
    out_audio_dir: Path,
    shootout_json: Path,
    overlap_guard: EvalOverlapGuard,
    ffmpeg_bin: str,
    dry_run: bool,
    audit: dict[str, Any],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Uses disjoint real human clips from local shootout corpus for $0 local smoke tests."""
    if not shootout_json.exists() and FALLBACK_SHOOTOUT_JSON.exists():
        shootout_json = FALLBACK_SHOOTOUT_JSON
    if not shootout_json.exists():
        return []
    rng = random.Random(seed + 101)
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
    # Interleave cv_names, cv_indian, and ami_spontaneous so even small --sample runs cover all three
    by_b: dict[str, list[dict[str, Any]]] = {"cv_names": [], "cv_indian": [], "ami_spontaneous": []}
    for m in disjoint:
        if m["bucket"] in by_b:
            by_b[m["bucket"]].append(m)
    clean_candidates: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_b.values()), default=0)
    for i in range(max_len):
        for b in ("cv_names", "cv_indian", "ami_spontaneous"):
            if i < len(by_b[b]):
                clean_candidates.append(by_b[b][i])
    # Never poison verbatim_anchor with unpunctuated ALL-CAPS AMI rows; use punctuated CV only.
    verbatim_candidates = [
        m for m in disjoint
        if m["bucket"] in ("cv_indian", "cv_names") and not (m["ref"].strip().isupper())
    ]

    used_ids: set[str] = set()
    for m in clean_candidates:
        if len(rows) >= clean_count:
            break
        raw_ref = m["ref"]
        style = "POLISHED"
        cleaned = raw_ref.strip() if m["bucket"].startswith("cv_") else deterministic_clean_spontaneous(raw_ref, style=style)
        if not m["bucket"].startswith("cv_"):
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

        # Real-audio name biasing when manifest names or extracted proper nouns are present
        manifest_names = [n for n in (m.get("names") or []) if n.lower() in cleaned.lower()]
        real_names = manifest_names or (_extract_proper_nouns(cleaned) if m["bucket"].startswith("cv_") else [])
        dictionary: list[str] = []
        screen_names: list[str] = []
        distractors: list[str] = []
        is_indian = m["bucket"] == "cv_indian" or "india" in (m.get("accent") or "").lower()

        if real_names:
            distractors = _pick_disjoint_distractors(rng, cleaned, count=rng.randint(3, 6))
            dictionary, screen_names = _split_names_and_distractors(rng, real_names, distractors)
            cat = "real_names_cv_indian" if is_indian else ("real_names_cv" if m["bucket"].startswith("cv_") else f"real_clean_{m['bucket']}")
        else:
            if rng.random() < 0.25:
                distractors = _pick_disjoint_distractors(rng, cleaned, count=rng.randint(4, 7))
                dictionary, screen_names = _split_names_and_distractors(rng, [], distractors)
            cat = "real_clean_cv_indian" if is_indian else (f"real_clean_{m['bucket']}")

        sys_prompt = prompts.full_system_prompt(style, dictionary=dictionary, screen_names=screen_names)
        rows.append(
            {
                "id": rid,
                "category": cat,
                "sub_category": cat,
                "source": f"local_{m['bucket']}",
                "voice": "human_indian" if is_indian else "human",
                "style": style,
                "audio_path": str(flac_path),
                "duration_sec": dur,
                "dictionary": dictionary,
                "screen_names": screen_names,
                "system_prompt": sys_prompt,
                "target": cleaned,
                "_spoken": raw_ref,
                "_must_keep": real_names,
                "_distractors": distractors,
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
        is_indian = m["bucket"] == "cv_indian" or "india" in (m.get("accent") or "").lower()
        rows.append(
            {
                "id": rid,
                "category": "verbatim_anchor",
                "sub_category": "verbatim_anchor_cv_indian" if is_indian else "verbatim_anchor_cv",
                "source": f"local_{m['bucket']}",
                "voice": "human_indian" if is_indian else "human",
                "style": "VERBATIM",
                "audio_path": str(flac_path),
                "duration_sec": dur,
                "dictionary": [],
                "screen_names": [],
                "system_prompt": prompts.full_system_prompt("VERBATIM"),
                "target": target,
                "_spoken": raw_ref,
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
    seed: int = 42,
    teacher_client: TeacherCleanupClient | None = None,
) -> list[dict[str, Any]]:
    """Streams real human audio from AMI (ihm) + Common Voice 17.0.

    - `real_clean_ami` requires `teacher_client` (`--teacher-mode api`) so AMI targets have
      natural internal punctuation instead of unpunctuated ALL-CAPS strings. When `--teacher-mode off`,
      unpunctuated ALL-CAPS AMI rows are NOT silently emitted into production HF runs.
    - `verbatim_anchor` defaults to 100% punctuated Common Voice 17.0 (50% Indian / 50% general,
      `ami_verb_target = 0`) so unpunctuated ALL-CAPS AMI never poisons verbatim anchors.
    """
    from datasets import Audio, load_dataset  # imported lazily so local Mac mini never needs datasets

    rng = random.Random(seed + 202)
    rows: list[dict[str, Any]] = []
    # v4 balance: 50% teacher-cleaned AMI / 50% Common Voice 17.0 when teacher is active;
    # if --teacher-mode off in HF mode, warn loudly and do NOT emit unpunctuated ALL-CAPS AMI rows.
    if teacher_client is None:
        msg = (
            "[WARN] --teacher-mode off with --real-source hf: skipping unpunctuated ALL-CAPS AMI "
            "rows to prevent punctuation regression (pass --teacher-mode api to include teacher-cleaned AMI); "
            "routing real_clean quota to punctuated Common Voice 17.0."
        )
        print(msg, file=sys.stderr, flush=True)
        audit["teacher_warning"] = msg
        ami_clean_target = 0
    else:
        ami_clean_target = round(clean_count * 0.50)
    cv_clean_target = clean_count - ami_clean_target
    # Never poison verbatim_anchor with unpunctuated ALL-CAPS AMI; 100% punctuated CV (50% Indian / 50% other).
    ami_verb_target = 0
    cv_verb_target = verbatim_count

    # 1. AMI ihm spontaneous meetings (only when teacher_client is enabled)
    if ami_clean_target > 0 or ami_verb_target > 0:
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
                assert teacher_client is not None
                style = "POLISHED" if (ami_clean_n % 3 != 0) else "CASUAL"
                cleaned, status = teacher_client.clean(raw_text, style=style, audit=audit)
                if cleaned is None:
                    audit["rejected_meaning_filter"][status] = audit["rejected_meaning_filter"].get(status, 0) + 1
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
                        "sub_category": "real_clean_ami",
                        "source": "hf_ami_ihm",
                        "voice": "human",
                        "style": style,
                        "audio_path": str(flac_path),
                        "duration_sec": saved_dur,
                        "dictionary": [],
                        "screen_names": [],
                        "system_prompt": prompts.full_system_prompt(style),
                        "target": cleaned,
                        "_spoken": raw_text,
                    }
                )
                ami_clean_n += 1

    # 2. Common Voice 17.0 English (prioritizing Indian/South Asian accents for 50% of clean & verbatim)
    cv_ds = None
    for repo in ("fixie-ai/common_voice_17_0", "fsicoli/common_voice_17_0", "mozilla-foundation/common_voice_17_0"):
        try:
            cv_ds = load_dataset(repo, "en", split="train", streaming=True)
            cv_ds = cv_ds.cast_column("audio", Audio(decode=False))
            print(f"[info] opened Common Voice repo: {repo}", flush=True)
            break
        except Exception as exc:
            print(f"[warn] could not open {repo}: {exc}", flush=True)
    if cv_ds is None:
        if cv_clean_target > 0 or cv_verb_target > 0:
            raise RuntimeError("Failed to open any parquet Common Voice 17.0 dataset repo")
        return rows

    cv_clean_n = 0
    cv_clean_indian_n = 0
    cv_clean_other_n = 0
    cv_clean_indian_target = round(cv_clean_target * 0.50)
    cv_clean_other_target = cv_clean_target - cv_clean_indian_target

    cv_verb_n = 0
    cv_verb_indian_n = 0
    cv_verb_other_n = 0
    cv_verb_indian_target = round(cv_verb_target * 0.50)
    cv_verb_other_target = cv_verb_target - cv_verb_indian_target

    # Real-audio name biasing quotas on cv_clean (~35% real names + distractors, ~15% negative distractors)
    cv_names_indian_target = round(cv_clean_indian_target * 0.35)
    cv_names_other_target = round(cv_clean_other_target * 0.35)
    cv_neg_indian_target = round(cv_clean_indian_target * 0.15)
    cv_neg_other_target = round(cv_clean_other_target * 0.15)
    cv_names_indian_n = 0
    cv_names_other_n = 0
    cv_neg_indian_n = 0
    cv_neg_other_n = 0

    indian_scan_limit = 25000

    for idx, ex in enumerate(cv_ds):
        if cv_clean_n >= cv_clean_target and cv_verb_n >= cv_verb_target:
            break
        sentence = (ex.get("sentence") or "").strip()
        if not sentence or len(sentence.split()) < 3:
            continue
        accent = (ex.get("accent") or "").lower()
        is_indian = "india" in accent or "south asia" in accent

        # Decide slot BEFORE decoding audio so scanning up to 25,000 rows for Indian accents is fast
        slot: str | None = None
        if is_indian:
            if cv_clean_indian_n < cv_clean_indian_target and cv_clean_n < cv_clean_target:
                slot = "clean"
            elif cv_verb_indian_n < cv_verb_indian_target and cv_verb_n < cv_verb_target:
                slot = "verb"
            elif cv_clean_n < cv_clean_target:
                slot = "clean"
            elif cv_verb_n < cv_verb_target:
                slot = "verb"
        else:
            if idx < indian_scan_limit:
                if cv_clean_other_n < cv_clean_other_target and cv_clean_n < cv_clean_target:
                    slot = "clean"
                elif cv_verb_other_n < cv_verb_other_target and cv_verb_n < cv_verb_target:
                    slot = "verb"
            else:
                if cv_clean_n < cv_clean_target:
                    slot = "clean"
                elif cv_verb_n < cv_verb_target:
                    slot = "verb"

        if slot is None:
            continue
        if overlap_guard.overlaps_text(sentence):
            audit["rejected_eval_overlap"] += 1
            continue

        try:
            arr, sr = _decode_hf_audio(ex["audio"], ffmpeg_bin)
        except Exception:
            continue
        dur = len(arr) / sr
        if dur < 1.0 or dur > 20.0 or float(np.sqrt(np.mean(arr**2))) < 1e-4:
            audit["rejected_duration"] += 1
            continue

        if slot == "clean":
            style = "POLISHED"
            rid = f"cv_clean_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)

            extracted_names = _extract_proper_nouns(sentence)
            dictionary: list[str] = []
            screen_names: list[str] = []
            distractors: list[str] = []
            must_keep: list[str] = []
            category = "real_clean_cv_indian" if is_indian else "real_clean_cv"

            names_needed = (
                cv_names_indian_n < cv_names_indian_target if is_indian else cv_names_other_n < cv_names_other_target
            )
            neg_needed = (
                cv_neg_indian_n < cv_neg_indian_target if is_indian else cv_neg_other_n < cv_neg_other_target
            )

            if extracted_names and names_needed:
                distractors = _pick_disjoint_distractors(rng, sentence, count=rng.randint(3, 6))
                dictionary, screen_names = _split_names_and_distractors(rng, extracted_names, distractors)
                must_keep = list(extracted_names)
                category = "real_names_cv_indian" if is_indian else "real_names_cv"
                if is_indian:
                    cv_names_indian_n += 1
                else:
                    cv_names_other_n += 1
            elif not extracted_names and neg_needed and rng.random() < 0.35:
                distractors = _pick_disjoint_distractors(rng, sentence, count=rng.randint(4, 7))
                dictionary, screen_names = _split_names_and_distractors(rng, [], distractors)
                if is_indian:
                    cv_neg_indian_n += 1
                else:
                    cv_neg_other_n += 1

            sys_prompt = prompts.full_system_prompt(style, dictionary=dictionary, screen_names=screen_names)
            rows.append(
                {
                    "id": rid,
                    "category": category,
                    "sub_category": category,
                    "source": "hf_common_voice_17",
                    "voice": "human_indian" if is_indian else "human",
                    "style": style,
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": dictionary,
                    "screen_names": screen_names,
                    "system_prompt": sys_prompt,
                    "target": sentence,
                    "_spoken": sentence,
                    "_must_keep": must_keep,
                    "_distractors": distractors,
                }
            )
            cv_clean_n += 1
            if is_indian:
                cv_clean_indian_n += 1
            else:
                cv_clean_other_n += 1
        else:
            rid = f"cv_verbatim_{idx:06d}"
            flac_path = out_audio_dir / f"{rid}.flac"
            saved_dur = round(dur, 2) if dry_run else _save_flac_16k(arr, sr, flac_path, ffmpeg_bin)
            rows.append(
                {
                    "id": rid,
                    "category": "verbatim_anchor",
                    "sub_category": "verbatim_anchor_cv_indian" if is_indian else "verbatim_anchor_cv",
                    "source": "hf_common_voice_17",
                    "voice": "human_indian" if is_indian else "human",
                    "style": "VERBATIM",
                    "audio_path": str(flac_path),
                    "duration_sec": saved_dur,
                    "dictionary": [],
                    "screen_names": [],
                    "system_prompt": prompts.full_system_prompt("VERBATIM"),
                    "target": sentence,
                    "_spoken": sentence,
                }
            )
            cv_verb_n += 1
            if is_indian:
                cv_verb_indian_n += 1
            else:
                cv_verb_other_n += 1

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
                try:
                    dur = await _synth_flac_one(
                        spec["spoken"],
                        spec["voice"],
                        flac_path,
                        ffmpeg_bin,
                        rate=spec.get("rate", "+0%"),
                    )
                except Exception as exc:
                    print(f"[warn] skipping failed synth {spec['id']}: {exc}", flush=True)
                    return None
                await asyncio.sleep(0.15)
        return {
            "id": spec["id"],
            "category": spec["category"],
            "sub_category": spec.get("sub_category", spec["category"]),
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
            "_exact_keep": spec.get("exact_keep", []),
            "_distractors": spec.get("distractors", []),
        }

    results = await asyncio.gather(*(one(s) for s in specs))
    return [r for r in results if r is not None]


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
        for tok in r.get("_exact_keep") or []:
            if tok not in target:
                reasons.append(f"missing_exact_keep:{tok}")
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
                "sub_category": r.get("sub_category", r["category"]),
                "source": r["source"],
                "voice": r["voice"],
                "style": r["style"],
                "audio_path": r["audio_path"],
                "duration_sec": float(r["duration_sec"]),
                "dictionary": list(r.get("dictionary") or []),
                "screen_names": list(r.get("screen_names") or []),
                "system_prompt": r["system_prompt"],
                "spoken": r.get("_spoken", ""),
                "target": target,
            }
        )

    return clean_rows, {"gate_failures_count": len(gate_failures), "gate_failures_sample": gate_failures[:10]}


def write_outputs(rows: list[dict[str, Any]], out_dir: Path, stats: dict[str, Any], dry_run: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "manifest.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if pa is not None and pq is not None:
        table = pa.Table.from_pylist(rows)
        parquet_path = out_dir / "train.parquet"
        pq.write_table(table, parquet_path)
    elif not dry_run:
        raise RuntimeError("pyarrow is required to write train.parquet outside --dry-run")

    stats_json = json.dumps(stats, indent=2, ensure_ascii=False)
    (out_dir / "audit_stats.json").write_text(stats_json, encoding="utf-8")
    (out_dir / "stats.json").write_text(stats_json, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "train_data")
    ap.add_argument("--eval-manifest", type=Path, default=DEFAULT_EVAL_MANIFEST)
    ap.add_argument("--shootout-json", type=Path, default=DEFAULT_SHOOTOUT_JSON)
    ap.add_argument("--target-rows", type=int, default=4000, help="Full training set size (default 4000)")
    ap.add_argument("--sample", type=int, default=0, help="Local smoke test size (overrides --target-rows)")
    ap.add_argument("--dry-run", action="store_true", help="Build metadata/prompts without synthesizing audio")
    ap.add_argument(
        "--real-source",
        choices=["auto", "hf", "local", "none"],
        default="auto",
        help="Where to source real human audio (default 'auto': local for <=100 rows, hf otherwise)",
    )
    ap.add_argument(
        "--user-recordings-zip",
        type=Path,
        default=None,
        help="Optional Hearsay labeled recordings zip (70%% train real_user_clean / 30%% held-out user_eval_manifest.jsonl)",
    )
    ap.add_argument(
        "--teacher-mode",
        choices=["api", "off"],
        default="off",
        help="Teacher cleanup mode for spontaneous AMI transcripts (default 'off' for offline dry-run; use 'api' for RunPod HF builds)",
    )
    ap.add_argument(
        "--teacher-url",
        default=DEFAULT_TEACHER_URL,
        help="OpenAI-compatible chat/completions URL for teacher cleanup",
    )
    ap.add_argument(
        "--teacher-model",
        default=DEFAULT_TEACHER_MODEL,
        help="Model ID sent to the OpenAI-compatible teacher endpoint",
    )
    ap.add_argument(
        "--teacher-api-key-env",
        default=DEFAULT_TEACHER_API_KEY_ENV,
        help="Environment variable name holding the teacher API key (optional for local servers)",
    )
    ap.add_argument(
        "--teacher-cache",
        type=Path,
        default=None,
        help="Path to JSONL cache storing (raw_text, style) -> cleaned_text teacher outputs",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ffmpeg", default=FFMPEG_BIN)
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    total_rows = args.sample if args.sample > 0 else args.target_rows
    real_source = args.real_source
    if real_source == "auto":
        real_source = "local" if total_rows <= 100 else "hf"

    teacher_client: TeacherCleanupClient | None = None
    if args.teacher_mode == "api":
        teacher_cache = args.teacher_cache or (args.out_dir / "teacher_cache.jsonl")
        api_key = os.environ.get(args.teacher_api_key_env, "") if args.teacher_api_key_env else ""
        teacher_client = TeacherCleanupClient(
            url=args.teacher_url,
            model=args.teacher_model,
            api_key=api_key,
            cache_path=teacher_cache,
        )

    # v4 rebalanced split: 48% real human (34% real clean + 14% verbatim) / 52% synthetic
    real_clean_target = max(1, round(total_rows * 0.34)) if real_source != "none" else 0
    verbatim_target = max(1, round(total_rows * 0.14)) if real_source != "none" else 0
    synth_target = max(0, total_rows - verbatim_target - real_clean_target)

    overlap_guard = EvalOverlapGuard(args.eval_manifest)
    audio_dir = args.out_dir / "audio"
    audit: dict[str, Any] = {
        "requested_rows": total_rows,
        "target_split": {
            "real_clean_target": real_clean_target,
            "verbatim_target": verbatim_target,
            "synth_target": synth_target,
        },
        "real_source": real_source,
        "teacher_mode": args.teacher_mode,
        "dry_run": args.dry_run,
        "user_train_rows": 0,
        "user_eval_rows": 0,
        "rejected_eval_overlap": 0,
        "rejected_duration": 0,
        "rejected_teacher_no_punct": 0,
        "rejected_teacher_meaning": 0,
        "rejected_meaning_filter": {},
    }

    real_rows: list[dict[str, Any]] = []
    if args.user_recordings_zip is not None:
        user_train_rows, user_eval_n = load_user_recordings_zip(
            zip_path=args.user_recordings_zip,
            out_dir=args.out_dir,
            out_audio_dir=audio_dir,
            overlap_guard=overlap_guard,
            ffmpeg_bin=args.ffmpeg,
            dry_run=args.dry_run,
            seed=args.seed,
            audit=audit,
        )
        real_rows.extend(user_train_rows)
        audit["user_train_rows"] = len(user_train_rows)
        audit["user_eval_rows"] = user_eval_n

    remaining_real_clean = max(0, real_clean_target - len(real_rows))
    if real_source == "local":
        real_rows.extend(
            build_real_rows_local(
                clean_count=remaining_real_clean,
                verbatim_count=verbatim_target,
                out_audio_dir=audio_dir,
                shootout_json=args.shootout_json,
                overlap_guard=overlap_guard,
                ffmpeg_bin=args.ffmpeg,
                dry_run=args.dry_run,
                audit=audit,
                seed=args.seed,
            )
        )
    elif real_source == "hf":
        real_rows.extend(
            build_real_rows_hf(
                clean_count=remaining_real_clean,
                verbatim_count=verbatim_target,
                out_audio_dir=audio_dir,
                overlap_guard=overlap_guard,
                ffmpeg_bin=args.ffmpeg,
                dry_run=args.dry_run,
                audit=audit,
                seed=args.seed,
                teacher_client=teacher_client,
            )
        )
    if teacher_client is not None:
        audit["teacher_api_calls"] = teacher_client.api_calls
        audit["teacher_cache_hits"] = teacher_client.cache_hits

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
    by_sub_category: dict[str, int] = {}
    by_style: dict[str, int] = {}
    by_voice: dict[str, int] = {}
    total_sec = 0.0
    total_bytes = 0
    for r in verified_rows:
        by_category[r["category"]] = by_category.get(r["category"], 0) + 1
        sc = r.get("sub_category", r["category"])
        by_sub_category[sc] = by_sub_category.get(sc, 0) + 1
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
        "by_sub_category": dict(sorted(by_sub_category.items())),
        "by_style": dict(sorted(by_style.items())),
        "by_voice": dict(sorted(by_voice.items())),
    }
    write_outputs(verified_rows, args.out_dir, stats, dry_run=args.dry_run)

    print(f"Built {len(verified_rows)} verified training rows in {args.out_dir}")
    print(f"  Audio: {stats['total_audio_hours']:.3f} hrs ({stats['total_audio_mb']:.2f} MB)")
    print(f"  Quality gate failures: {stats['gate_failures_count']}")
    print(f"  Eval overlap: {stats['eval_overlap_verified']}")
    print(f"  By style: {stats['by_style']}")
    print(f"  By category: {stats['by_category']}")
    print(f"  By sub_category: {stats['by_sub_category']}")
    return 0 if stats["gate_failures_count"] == 0 and len(verified_rows) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
