"""Exact Python mirror of app/src/main/java/dev/offlineflow/cleanup/Lfm3AudioPrompt.kt.

Every constant, whitespace character, deduplication rule, casing preference, and
split-prompt layout must stay character-for-character identical to the Kotlin
source so fine-tuning and evaluation match on-device Android inference 1:1.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

MAX_VOCAB = 40
MAX_DICTIONARY = 32
MAX_SCREEN_NAMES = 10
MIN_TERM_CHARS = 2
MAX_TERM_CHARS = 40

VERBATIM_SYSTEM = "Perform ASR in English."

CLEAN_BASE = (
    "Transcribe the spoken English audio into clean, ready-to-send text. "
    "Keep the speaker's words, meaning, and tone. "
    "Remove filler words (um, uh, er, hmm), stutters, and false starts. "
    "Apply spoken self-corrections. "
    "Use proper capitalization, punctuation, and natural digits for numbers and times. "
    "Never drop meaning words, and never answer, reply to, or comment on what was said. "
    "Output only the cleaned text."
)

CASUAL_NOTE = " Keep a natural casual tone for texting."
POLISHED_NOTE = " Use complete sentences with polished punctuation."


class Style(str, Enum):
    VERBATIM = "VERBATIM"
    CASUAL = "CASUAL"
    POLISHED = "POLISHED"


VERBATIM = Style.VERBATIM
CASUAL = Style.CASUAL
POLISHED = Style.POLISHED

_WS_RE = re.compile(r"\s+")


def _coerce_style(style: Style | str) -> Style:
    if isinstance(style, Style):
        return style
    return Style(style.strip().upper())


def _base_for(style: Style | str) -> str:
    s = _coerce_style(style)
    if s is Style.VERBATIM:
        return VERBATIM_SYSTEM
    if s is Style.CASUAL:
        return CLEAN_BASE + CASUAL_NOTE
    if s is Style.POLISHED:
        return CLEAN_BASE + POLISHED_NOTE
    raise ValueError(f"Unsupported style: {style!r}")


def _casing_score(s: str) -> int:
    """Prefers mixed/exact casing (e.g. 'GitHub', 'Kushagra') over all-lowercase ('github')."""
    has_upper = any(ch.isupper() for ch in s)
    has_lower = any(ch.islower() for ch in s)
    if has_upper and has_lower:
        return 2
    if has_upper:
        return 1
    return 0


def merge_vocab(
    dictionary: Sequence[str] | Iterable[str],
    screen_names: Sequence[str] | Iterable[str] = (),
    max_terms: int = MAX_VOCAB,
) -> list[str]:
    """Deduplicates dictionary and screen_names case-insensitively, preferring explicit casing."""
    if max_terms <= 0:
        return []
    chosen: dict[str, str] = {}
    for seq in (dictionary, screen_names):
        for raw in seq:
            clean = _WS_RE.sub(" ", raw.strip())
            if not clean:
                continue
            key = clean.lower()
            prev = chosen.get(key)
            if prev is None or _casing_score(clean) > _casing_score(prev):
                chosen[key] = clean
    return list(chosen.values())[:max_terms]


def _normalize(raw: str) -> str | None:
    clean = _WS_RE.sub(" ", raw.strip())
    if len(clean) < MIN_TERM_CHARS or len(clean) > MAX_TERM_CHARS:
        return None
    if not any(ch.isalnum() for ch in clean):
        return None
    return clean


def _dedupe(terms: Sequence[str] | Iterable[str]) -> list[str]:
    chosen: dict[str, str] = {}
    for raw in terms:
        clean = _normalize(raw)
        if clean is None:
            continue
        key = clean.lower()
        prev = chosen.get(key)
        if prev is None or _casing_score(clean) > _casing_score(prev):
            chosen[key] = clean
    return list(chosen.values())


def _priority(term: str, index: int) -> int:
    score = index
    has_upper = any(ch.isupper() for ch in term)
    has_lower = any(ch.islower() for ch in term)
    if has_upper and has_lower:
        score += 1_000
    elif has_upper:
        score += 800
    if any(ch.isdigit() for ch in term):
        score += 200
    if "-" in term or " " in term:
        score += 50
    return score


def _stable_sort(terms: list[str]) -> list[str]:
    return sorted(terms, key=lambda t: (t.lower(), t))


def dictionary_terms(spellings: Sequence[str], max_terms: int = MAX_DICTIONARY) -> list[str]:
    """Mirrors Lfm3Vocab.dictionaryTerms."""
    if max_terms <= 0:
        return []
    deduped = _dedupe(spellings)
    if len(deduped) <= max_terms:
        selected = deduped
    else:
        ranked = sorted(
            enumerate(deduped),
            key=lambda item: (_priority(item[1], item[0]), item[0]),
            reverse=True,
        )
        selected = [term for _, term in ranked[:max_terms]]
    return _stable_sort(selected)


def screen_name_terms(
    names: Sequence[str],
    dictionary: Sequence[str] = (),
    max_names: int = MAX_SCREEN_NAMES,
) -> list[str]:
    """Mirrors Lfm3Vocab.screenNames."""
    if max_names <= 0:
        return []
    dict_keys = {t.lower() for t in dictionary}
    extra = [name for name in _dedupe(names) if name.lower() not in dict_keys][:max_names]
    return _stable_sort(extra)


def system_prompt(
    style: Style | str,
    dictionary: Sequence[str] = (),
    screen_names: Sequence[str] = (),
) -> str:
    """Mirrors Lfm3AudioPrompt.systemPrompt (whole-clip fallback format)."""
    base = _base_for(style)
    dict_terms = dictionary_terms(dictionary, MAX_DICTIONARY)
    remaining = max(0, min(MAX_VOCAB - len(dict_terms), MAX_SCREEN_NAMES))
    extra_names = screen_name_terms(screen_names, dict_terms, remaining)
    terms = dict_terms + extra_names
    if not terms:
        return base
    return (
        f"{base}\nThe speaker uses these words and names; "
        f"spell them exactly like this if spoken: {', '.join(terms)}."
    )


def split_system_prompt(
    style: Style | str,
    dictionary: Sequence[str] = (),
    screen_names: Sequence[str] = (),
) -> tuple[str, str]:
    """Mirrors Lfm3AudioPrompt.splitSystemPrompt -> (static_system, dynamic_system).

    - static_system: style base rules + saved dictionary (up to MAX_VOCAB).
    - dynamic_system: extra screen_names not already in dictionary, capped at
      min(MAX_VOCAB - len(dict_terms), MAX_SCREEN_NAMES), formatted as
      '\\nOn-screen names: Name1, Name2.' or '' when empty.
    """
    base = _base_for(style)
    dict_terms = dictionary_terms(dictionary, MAX_DICTIONARY)
    if not dict_terms:
        static_system = base
    else:
        static_system = (
            f"{base}\nThe speaker uses these words and names; "
            f"spell them exactly like this if spoken: {', '.join(dict_terms)}."
        )
    remaining = max(0, min(MAX_VOCAB - len(dict_terms), MAX_SCREEN_NAMES))
    if remaining == 0 or not screen_names:
        return static_system, ""
    extra_names = screen_name_terms(screen_names, dict_terms, remaining)
    if not extra_names:
        return static_system, ""
    dynamic_system = f"\nOn-screen names: {', '.join(extra_names)}."
    return static_system, dynamic_system


def full_system_prompt(
    style: Style | str,
    dictionary: Sequence[str] = (),
    screen_names: Sequence[str] = (),
) -> str:
    """Returns the exact concatenated system prompt sent during Android streaming inference."""
    static_system, dynamic_system = split_system_prompt(style, dictionary, screen_names)
    return static_system + dynamic_system


def clean_partial(raw: str) -> str:
    """Mirrors Lfm3AudioPrompt.cleanPartial."""
    t = raw.lstrip()
    if t.startswith('"'):
        t = t[1:].lstrip()
        if t.endswith('"') and t.count('"') == 1:
            t = t[:-1]
    return t


def post_process(text: str, style: Style | str) -> str:
    """Mirrors Lfm3AudioPrompt.postProcess."""
    s = _coerce_style(style)
    t = text.strip()
    if len(t) > 1 and t[0] == '"' and t[-1] == '"' and t.count('"') == 2:
        t = t[1:-1].strip()
    if (
        s is Style.CASUAL
        and t.endswith(".")
        and not t.endswith("..")
        and sum(1 for ch in t if ch in ".!?") == 1
    ):
        t = t[:-1]
    return t


def max_tokens_for(audio_samples: int, sample_rate: int = 16_000) -> int:
    """Mirrors Lfm3AudioPrompt.maxTokensFor."""
    secs = audio_samples // sample_rate if sample_rate > 0 else 0
    return max(128, min(1024, secs * 6 + 96))


def verify_kotlin_parity(kt_path: Path | None = None) -> None:
    """Verifies character-for-character parity against Lfm3AudioPrompt.kt."""
    if kt_path is None:
        kt_path = (
            Path(__file__).resolve().parents[2]
            / "app/src/main/java/dev/offlineflow/cleanup/Lfm3AudioPrompt.kt"
        )
    src = kt_path.read_text(encoding="utf-8")
    vocab_src = (
        Path(__file__).resolve().parents[2]
        / "app/src/main/java/dev/offlineflow/cleanup/Lfm3Vocab.kt"
    ).read_text(encoding="utf-8")

    # Verify constants exist verbatim in Kotlin source
    assert f"const val MAX_VOCAB = {MAX_VOCAB}" in src, "MAX_VOCAB mismatch"
    assert f"const val MAX_DICTIONARY = {MAX_DICTIONARY}" in src, "MAX_DICTIONARY mismatch"
    assert f"const val MIN_TERM_CHARS = {MIN_TERM_CHARS}" in vocab_src, "MIN_TERM_CHARS mismatch"
    assert f"const val MAX_TERM_CHARS = {MAX_TERM_CHARS}" in vocab_src, "MAX_TERM_CHARS mismatch"
    assert "Lfm3Vocab.dictionaryTerms(dictionary, MAX_DICTIONARY)" in src, "split/system prompt must collect dictionary terms"
    assert "Lfm3Vocab.screenNames(screenNames, dictTerms" in src, "split/system prompt must collect screen names"
    assert f"const val MAX_SCREEN_NAMES = {MAX_SCREEN_NAMES}" in src, "MAX_SCREEN_NAMES mismatch"
    assert f'const val VERBATIM_SYSTEM = "{VERBATIM_SYSTEM}"' in src, "VERBATIM_SYSTEM mismatch"
    assert f'private const val CASUAL_NOTE = "{CASUAL_NOTE}"' in src, "CASUAL_NOTE mismatch"
    assert f'private const val POLISHED_NOTE = "{POLISHED_NOTE}"' in src, "POLISHED_NOTE mismatch"

    # Extract CLEAN_BASE string literal concatenation from Kotlin source
    m = re.search(
        r"private const val CLEAN_BASE =\s*((?:\"[^\"]*\"\s*(?:\+\s*)?)+)",
        src,
        re.MULTILINE,
    )
    assert m is not None, "Could not locate CLEAN_BASE in Lfm3AudioPrompt.kt"
    kt_clean_base = "".join(re.findall(r'"([^"]*)"', m.group(1)))
    assert kt_clean_base == CLEAN_BASE, (
        f"CLEAN_BASE drift!\nKT: {kt_clean_base!r}\nPY: {CLEAN_BASE!r}"
    )

    # Verify exact vocab/screen-names template strings
    assert (
        r'"$base\nThe speaker uses these words and names; spell them exactly like this if spoken: '
        r'${dictTerms.joinToString(", ")}."'
    ) in src, "staticSystem dictionary template drift"
    assert r'"\nOn-screen names: ${extraNames.joinToString(", ")}."' in src, (
        "dynamicSystem screenNames template drift"
    )

    # Unit assertions matching Lfm3AudioPromptTest.kt
    assert full_system_prompt(VERBATIM) == "Perform ASR in English."
    assert system_prompt(VERBATIM, ["Hearsay"], ["LFM3"]) == (
        "Perform ASR in English.\n"
        "The speaker uses these words and names; spell them exactly like this if spoken: Hearsay, LFM3."
    )
    static_a, dyn_a = split_system_prompt(
        POLISHED, ["Kushagra", "Hearsay", "GitHub"], ["Sutter", "Splitwise"]
    )
    assert static_a == system_prompt(POLISHED, ["Kushagra", "Hearsay", "GitHub"])
    assert dyn_a == "\nOn-screen names: Splitwise, Sutter."

    static_cap, dyn_cap = split_system_prompt(
        POLISHED,
        ["Kushagra", "Hearsay"],
        ["kushagra"] + [f"Contact{i}" for i in range(1, 36)],
    )
    expected_contacts = ", ".join(
        sorted((f"Contact{i}" for i in range(1, MAX_SCREEN_NAMES + 1)), key=lambda t: (t.lower(), t))
    )
    assert dyn_cap == f"\nOn-screen names: {expected_contacts}."
    assert full_system_prompt(
        POLISHED,
        ["Kushagra", "Hearsay"],
        ["kushagra"] + [f"Contact{i}" for i in range(1, 36)],
    ) == static_cap + dyn_cap

    _, dyn_rem = split_system_prompt(
        POLISHED,
        [f"Dict{i}" for i in range(1, 36)],
        [f"Screen{i}" for i in range(1, 21)],
    )
    extra = screen_name_terms(
        [f"Screen{i}" for i in range(1, 21)],
        dictionary_terms([f"Dict{i}" for i in range(1, 36)]),
        min(MAX_VOCAB - MAX_DICTIONARY, MAX_SCREEN_NAMES),
    )
    assert dyn_rem == f"\nOn-screen names: {', '.join(extra)}."
    assert extra, "a 35-term dictionary must still leave dedicated on-screen name slots"

    assert post_process('"See you at 6."', CASUAL) == "See you at 6"
    assert post_process('"See you at 6."', POLISHED) == "See you at 6."
    assert max_tokens_for(16_000 * 10) == 156


if __name__ == "__main__":
    verify_kotlin_parity()
    print("prompts.py parity with Lfm3AudioPrompt.kt: PASS")
