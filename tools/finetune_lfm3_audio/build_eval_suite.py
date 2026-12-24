#!/usr/bin/env python3
"""Build the deterministic 62-case held-out audio cleanup evaluation suite.

Generates compact 16 kHz mono WAV files for synthetic stress cases using edge_tts
+ ffmpeg, and references existing real human clips from hearsay-shootout/audio/
without duplicating binary data. Writes tools/finetune_lfm3_audio/eval_data/manifest.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import edge_tts
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "eval_data"
DEFAULT_SHOOTOUT_DIR = Path("/Users/kushagrakshatri/hearsay-shootout")
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

VOICES = {
    "in_m": "en-IN-PrabhatNeural",
    "in_f": "en-IN-NeerjaNeural",
    "us_m": "en-US-AndrewNeural",
    "us_f": "en-US-JennyNeural",
}

# Distractor pool guaranteed absent from every spoken eval clip.
DISTRACTOR_POOL = [
    "Bhubaneswar",
    "Chaitanya",
    "Kubernetes",
    "Shashank",
    "Databricks",
    "Ananya",
    "Zelensky",
    "PostgreSQL",
    "Meenakshi",
    "Snowflake",
    "Siddharth",
    "Terraform",
]


def _pick_distractors(offset: int, count: int = 7) -> list[str]:
    n = len(DISTRACTOR_POOL)
    return [DISTRACTOR_POOL[(offset + i) % n] for i in range(count)]


def build_eval_specs(shootout_dir: Path) -> list[dict[str, Any]]:
    """Returns the 62 deterministic held-out evaluation cases across 7 buckets."""
    specs: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Bucket 1: fillers (8 synthetic clips across Indian + US voices)
    # -------------------------------------------------------------------------
    filler_cases = [
        {
            "id": "fillers_01_antigravity_patch",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": (
                "Stage it for the next build that we do, um, and also on a side note, "
                "wanted to confirm you used Antigravity to patch it, right?"
            ),
            "target": (
                "Stage it for the next build that we do, and also on a side note, "
                "wanted to confirm you used Antigravity to patch it, right?"
            ),
            "dictionary": ["Antigravity"],
            "screen_names": [],
            "must_remove": ["um"],
            "must_keep": ["stage", "next build", "side note", "confirm", "antigravity", "patch"],
        },
        {
            "id": "fillers_02_eveng2_vsp",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": (
                "Yes, please dig into Even-G2 and the R1 ring using my VSP reimbursement, "
                "uhm, and yeah, I think rings are a cool concept, right?"
            ),
            "target": (
                "Yes, please dig into Even-G2 and the R1 ring using my VSP reimbursement, "
                "and yeah, I think rings are a cool concept, right?"
            ),
            "dictionary": ["Even-G2", "R1", "VSP"],
            "screen_names": [],
            "must_remove": ["uhm", "um"],
            "must_keep": ["dig into", "even-g2", "r1", "vsp", "reimbursement", "cool concept"],
        },
        {
            "id": "fillers_03_you_know_release",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": (
                "So, uh, we should probably wait until Monday to cut the release because, "
                "you know, QA hasn't signed off on the payment flow yet."
            ),
            "target": (
                "We should probably wait until Monday to cut the release because "
                "QA hasn't signed off on the payment flow yet."
            ),
            "dictionary": ["QA"],
            "screen_names": [],
            "must_remove": ["uh", "you know"],
            "must_keep": ["wait", "monday", "release", "hasn't", "payment flow"],
        },
        {
            "id": "fillers_04_like_sort_of",
            "voice": VOICES["us_m"],
            "style": "CASUAL",
            "spoken": (
                "I was, like, sort of thinking we could grab Thai food near downtown "
                "after the gym, um, if you're not too tired."
            ),
            "target": (
                "I was thinking we could grab Thai food near downtown "
                "after the gym if you're not too tired"
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["um", "like", "sort of"],
            "must_keep": ["thai food", "downtown", "gym", "not", "tired"],
        },
        {
            "id": "fillers_05_i_mean_latency",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": (
                "I mean, the battery life looks solid, uh, but we still need to shave "
                "at least two hundred milliseconds off cold start latency."
            ),
            "target": (
                "The battery life looks solid, but we still need to shave "
                "at least 200 milliseconds off cold start latency."
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["i mean", "uh"],
            "must_keep": ["battery life", "solid", "shave", "cold start", "latency"],
        },
        {
            "id": "fillers_06_multi_um_uh",
            "voice": VOICES["in_f"],
            "style": "CASUAL",
            "spoken": (
                "Hey, um, can you check if the package arrived at the front desk, uh, "
                "because I won't be home until seven?"
            ),
            "target": (
                "Hey, can you check if the package arrived at the front desk "
                "because I won't be home until 7?"
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["um", "uh"],
            "must_keep": ["package", "front desk", "won't", "home"],
        },
        {
            "id": "fillers_07_you_know_like_design",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": (
                "The new onboarding screen is, you know, way cleaner now, and, like, "
                "users don't get stuck on the microphone permission dialog anymore."
            ),
            "target": (
                "The new onboarding screen is way cleaner now, and "
                "users don't get stuck on the microphone permission dialog anymore."
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["you know", "like"],
            "must_keep": ["onboarding", "cleaner", "don't", "microphone", "permission"],
        },
        {
            "id": "fillers_08_uhm_sort_of_calendar",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": (
                "Uhm, I sort of forgot to attach the updated invoice, so I'm sending "
                "a fresh copy right now."
            ),
            "target": (
                "I forgot to attach the updated invoice, so I'm sending "
                "a fresh copy right now."
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["uhm", "um", "sort of"],
            "must_keep": ["forgot", "attach", "invoice", "sending", "fresh copy"],
        },
    ]
    for c in filler_cases:
        specs.append({"bucket": "fillers", "source": "edge_tts", **c})

    # -------------------------------------------------------------------------
    # Bucket 2: restarts (8 synthetic clips: retroactive self-corrections)
    # -------------------------------------------------------------------------
    restart_cases = [
        {
            "id": "restarts_01_tuesday_thursday",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "Let's meet Tuesday at 3, actually no, make it Thursday at 4:30.",
            "target": "Let's meet Thursday at 4:30.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["tuesday", "actually no"],
            "must_keep": ["meet", "thursday", "4:30"],
        },
        {
            "id": "restarts_02_john_mike",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "Send the deck to John, sorry Mike, before noon.",
            "target": "Send the deck to Mike before noon.",
            "dictionary": [],
            "screen_names": ["Mike", "John"],
            "must_remove": ["john", "sorry"],
            "must_keep": ["deck", "mike", "noon"],
        },
        {
            "id": "restarts_03_parakeet_lfm3",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "I think we should use Parakeet, wait no, scratch that, let's stick with LFM3 Audio.",
            "target": "Let's stick with LFM3 Audio.",
            "dictionary": ["Parakeet", "LFM3 Audio"],
            "screen_names": [],
            "must_remove": ["parakeet", "wait no", "scratch that"],
            "must_keep": ["stick", "lfm3", "audio"],
        },
        {
            "id": "restarts_04_milk_eggs",
            "voice": VOICES["us_m"],
            "style": "CASUAL",
            "spoken": "Pick up milk, eggs, no wait not eggs, just milk and oat bread.",
            "target": "Pick up milk and oat bread",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["eggs", "no wait"],
            "must_keep": ["milk", "oat bread"],
        },
        {
            "id": "restarts_05_march_date",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": "Book the flight for March 10th, I mean March 12th, in the morning.",
            "target": "Book the flight for March 12th in the morning.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["10th", "tenth", "i mean"],
            "must_keep": ["flight", "march", "12", "morning"],
        },
        {
            "id": "restarts_06_budget_amount",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "Set the travel budget to 500 dollars, actually make that 750 dollars.",
            "target": "Set the travel budget to $750.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["500", "five hundred", "actually"],
            "must_keep": ["travel budget", "750"],
        },
        {
            "id": "restarts_07_friday_wednesday",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": "Push the demo to Friday, wait never mind, keep it on Wednesday.",
            "target": "Keep the demo on Wednesday.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["friday", "never mind"],
            "must_keep": ["demo", "wednesday"],
        },
        {
            "id": "restarts_08_airbnb_hotel",
            "voice": VOICES["us_m"],
            "style": "CASUAL",
            "spoken": "We could rent an Airbnb in Austin, no wait, let's book a hotel downtown instead.",
            "target": "Let's book a hotel downtown instead",
            "dictionary": ["Airbnb"],
            "screen_names": [],
            "must_remove": ["airbnb", "no wait"],
            "must_keep": ["hotel", "downtown", "instead"],
        },
    ]
    for c in restart_cases:
        specs.append({"bucket": "restarts", "source": "edge_tts", **c})

    # -------------------------------------------------------------------------
    # Bucket 3: numbers_digits (6 synthetic clips)
    # -------------------------------------------------------------------------
    numbers_cases = [
        {
            "id": "numbers_01_weight_159",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "Sutter had my weight at one fifty nine pounds.",
            "target": "Sutter had my weight at 159 pounds.",
            "dictionary": ["Sutter"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["sutter", "weight", "159", "pounds"],
        },
        {
            "id": "numbers_02_build_104",
            "voice": VOICES["us_m"],
            "style": "CASUAL",
            "spoken": "Check build one oh four.",
            "target": "Check build 104",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["check", "build", "104"],
        },
        {
            "id": "numbers_03_time_730",
            "voice": VOICES["in_f"],
            "style": "CASUAL",
            "spoken": "Meet at seven thirty PM.",
            "target": "Meet at 7:30 PM",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["meet", "7:30"],
        },
        {
            "id": "numbers_04_splitwise_4250",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "Split forty two dollars and fifty cents on Splitwise.",
            "target": "Split $42.50 on Splitwise.",
            "dictionary": ["Splitwise"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["split", "42.50", "splitwise"],
        },
        {
            "id": "numbers_05_phone_number",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "Call me at six six nine two five zero eight five one four.",
            "target": "Call me at 669-250-8514.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["call me", "669", "250", "8514"],
        },
        {
            "id": "numbers_06_room_2_583",
            "voice": VOICES["us_m"],
            "style": "CASUAL",
            "spoken": "Room two dash five eight three.",
            "target": "Room 2-583",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["room", "2-583"],
        },
    ]
    for c in numbers_cases:
        specs.append({"bucket": "numbers_digits", "source": "edge_tts", **c})

    # -------------------------------------------------------------------------
    # Bucket 4: names_dict (8 synthetic + 8 real cv_names = 16 clips)
    # Each includes 6-8 unrelated distractors to test BOTH recall and zero hallucination!
    # -------------------------------------------------------------------------
    synth_names_cases = [
        {
            "id": "names_synth_01_mugdha_pleasanton",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "Tell Mugdha we're leaving Pleasanton around six so she can grab a table.",
            "target": "Tell Mugdha we're leaving Pleasanton around 6 so she can grab a table.",
            "dictionary": ["Pleasanton"] + _pick_distractors(0, 4),
            "screen_names": ["Mugdha"] + _pick_distractors(4, 3),
            "target_names": ["Mugdha", "Pleasanton"],
            "distractors": _pick_distractors(0, 7),
            "must_remove": [],
            "must_keep": ["mugdha", "pleasanton", "table"],
        },
        {
            "id": "names_synth_02_wispr_gemini",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": "Compare Wispr Flow against Gemini 4 Neon on short voice notes.",
            "target": "Compare Wispr Flow against Gemini 4 Neon on short voice notes.",
            "dictionary": ["Wispr Flow", "Gemini 4 Neon"] + _pick_distractors(2, 4),
            "screen_names": _pick_distractors(6, 3),
            "target_names": ["Wispr Flow", "Gemini 4 Neon"],
            "distractors": _pick_distractors(2, 7),
            "must_remove": [],
            "must_keep": ["wispr flow", "gemini 4 neon", "voice notes"],
        },
        {
            "id": "names_synth_03_eveng2_antigravity",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": "Ask Kushagra if Antigravity already shipped the Even-G2 Bluetooth fix.",
            "target": "Ask Kushagra if Antigravity already shipped the Even-G2 Bluetooth fix.",
            "dictionary": ["Kushagra", "Antigravity", "Even-G2"] + _pick_distractors(3, 4),
            "screen_names": _pick_distractors(7, 3),
            "target_names": ["Kushagra", "Antigravity", "Even-G2"],
            "distractors": _pick_distractors(3, 7),
            "must_remove": [],
            "must_keep": ["kushagra", "antigravity", "even-g2", "bluetooth"],
        },
        {
            "id": "names_synth_04_sutter_splitwise",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "I uploaded the Sutter copay receipt and logged it on Splitwise for Mugdha.",
            "target": "I uploaded the Sutter copay receipt and logged it on Splitwise for Mugdha.",
            "dictionary": ["Sutter", "Splitwise"] + _pick_distractors(1, 3),
            "screen_names": ["Mugdha"] + _pick_distractors(4, 4),
            "target_names": ["Sutter", "Splitwise", "Mugdha"],
            "distractors": _pick_distractors(1, 7),
            "must_remove": [],
            "must_keep": ["sutter", "copay", "splitwise", "mugdha"],
        },
        {
            "id": "names_synth_05_kushagra_wispr",
            "voice": VOICES["us_f"],
            "style": "CASUAL",
            "spoken": "Kushagra says the new dictation bar feels faster than Wispr Flow on Pixel.",
            "target": "Kushagra says the new dictation bar feels faster than Wispr Flow on Pixel",
            "dictionary": ["Wispr Flow"] + _pick_distractors(5, 4),
            "screen_names": ["Kushagra"] + _pick_distractors(9, 3),
            "target_names": ["Kushagra", "Wispr Flow"],
            "distractors": _pick_distractors(5, 7),
            "must_remove": [],
            "must_keep": ["kushagra", "dictation", "wispr flow", "pixel"],
        },
        {
            "id": "names_synth_06_antigravity_neon",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": "Run the benchmark in Antigravity using Gemini 4 Neon before we merge.",
            "target": "Run the benchmark in Antigravity using Gemini 4 Neon before we merge.",
            "dictionary": ["Antigravity", "Gemini 4 Neon"] + _pick_distractors(6, 4),
            "screen_names": _pick_distractors(10, 3),
            "target_names": ["Antigravity", "Gemini 4 Neon"],
            "distractors": _pick_distractors(6, 7),
            "must_remove": [],
            "must_keep": ["benchmark", "antigravity", "gemini 4 neon", "merge"],
        },
        {
            "id": "names_synth_07_pleasanton_sutter",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": "My lab appointment at Sutter in Pleasanton got moved to nine fifteen.",
            "target": "My lab appointment at Sutter in Pleasanton got moved to 9:15.",
            "dictionary": ["Sutter"] + _pick_distractors(7, 3),
            "screen_names": ["Pleasanton"] + _pick_distractors(10, 3),
            "target_names": ["Sutter", "Pleasanton"],
            "distractors": _pick_distractors(7, 6),
            "must_remove": [],
            "must_keep": ["sutter", "pleasanton", "9:15"],
        },
        {
            "id": "names_synth_08_eveng2_splitwise",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "Don't add the Even-G2 charger to Splitwise, I'll cover that one myself.",
            "target": "Don't add the Even-G2 charger to Splitwise, I'll cover that one myself.",
            "dictionary": ["Even-G2", "Splitwise"] + _pick_distractors(8, 4),
            "screen_names": _pick_distractors(0, 3),
            "target_names": ["Even-G2", "Splitwise"],
            "distractors": _pick_distractors(8, 4) + _pick_distractors(0, 3),
            "must_remove": [],
            "must_keep": ["don't", "even-g2", "splitwise", "myself"],
        },
    ]
    for c in synth_names_cases:
        specs.append({"bucket": "names_dict", "source": "edge_tts", **c})

    # 8 real human clips from cv_names (existing WAVs in shootout_dir/audio/)
    real_cv_names = [
        {
            "id": "names_real_01_mozilla",
            "wav": str(shootout_dir / "audio/044_cv_names.wav"),
            "style": "POLISHED",
            "target": "How is Mozilla going to handle ambiguities like Queue and Cue?",
            "dictionary": ["Mozilla", "Queue", "Cue"] + _pick_distractors(0, 4),
            "screen_names": _pick_distractors(4, 3),
            "target_names": ["Mozilla", "Queue", "Cue"],
            "distractors": _pick_distractors(0, 7),
            "must_remove": [],
            "must_keep": ["mozilla", "ambiguities", "queue", "cue"],
        },
        {
            "id": "names_real_02_emile_montigny",
            "wav": str(shootout_dir / "audio/054_cv_names.wav"),
            "style": "POLISHED",
            "target": "An important person in the life of Emile Claus was the painter Jenny Montigny.",
            "dictionary": ["Emile Claus"] + _pick_distractors(1, 3),
            "screen_names": ["Jenny Montigny"] + _pick_distractors(4, 4),
            "target_names": ["Emile Claus", "Jenny Montigny"],
            "distractors": _pick_distractors(1, 7),
            "must_remove": [],
            "must_keep": ["emile claus", "painter", "jenny montigny"],
        },
        {
            "id": "names_real_03_west_redding",
            "wav": str(shootout_dir / "audio/056_cv_names.wav"),
            "style": "POLISHED",
            "target": "There is also a garnet mine in West Redding.",
            "dictionary": ["West Redding"] + _pick_distractors(2, 4),
            "screen_names": _pick_distractors(6, 3),
            "target_names": ["West Redding"],
            "distractors": _pick_distractors(2, 7),
            "must_remove": [],
            "must_keep": ["garnet", "mine", "west redding"],
        },
        {
            "id": "names_real_04_keaton_buster",
            "wav": str(shootout_dir / "audio/043_cv_names.wav"),
            "style": "POLISHED",
            "target": "Joe Keaton disapproved of films, and Buster also had reservations about the medium.",
            "dictionary": ["Joe Keaton", "Buster"] + _pick_distractors(3, 4),
            "screen_names": _pick_distractors(7, 3),
            "target_names": ["Joe Keaton", "Buster"],
            "distractors": _pick_distractors(3, 7),
            "must_remove": [],
            "must_keep": ["joe keaton", "disapproved", "buster", "reservations"],
        },
        {
            "id": "names_real_05_washwood_heath",
            "wav": str(shootout_dir / "audio/047_cv_names.wav"),
            "style": "POLISHED",
            "target": "These locomotives are serviced at Washwood Heath.",
            "dictionary": _pick_distractors(4, 3),
            "screen_names": ["Washwood Heath"] + _pick_distractors(7, 4),
            "target_names": ["Washwood Heath"],
            "distractors": _pick_distractors(4, 7),
            "must_remove": [],
            "must_keep": ["locomotives", "serviced", "washwood heath"],
        },
        {
            "id": "names_real_06_silkworm_pupa",
            "wav": str(shootout_dir / "audio/049_cv_names.wav"),
            "style": "POLISHED",
            "target": "The immersion in hot water also kills the Silkworm Pupa.",
            "dictionary": ["Silkworm Pupa"] + _pick_distractors(5, 4),
            "screen_names": _pick_distractors(9, 3),
            "target_names": ["Silkworm Pupa"],
            "distractors": _pick_distractors(5, 7),
            "must_remove": [],
            "must_keep": ["immersion", "hot water", "silkworm pupa"],
        },
        {
            "id": "names_real_07_steve_lane",
            "wav": str(shootout_dir / "audio/050_cv_names.wav"),
            "style": "POLISHED",
            "target": "She married her business partner, Steve Lane.",
            "dictionary": _pick_distractors(6, 3),
            "screen_names": ["Steve Lane"] + _pick_distractors(9, 3),
            "target_names": ["Steve Lane"],
            "distractors": _pick_distractors(6, 6),
            "must_remove": [],
            "must_keep": ["married", "business partner", "steve lane"],
        },
        {
            "id": "names_real_08_david_holmes",
            "wav": str(shootout_dir / "audio/053_cv_names.wav"),
            "style": "POLISHED",
            "target": "Her Intro later appeared on the David Holmes essential collection.",
            "dictionary": ["David Holmes"] + _pick_distractors(7, 4),
            "screen_names": _pick_distractors(11, 2),
            "target_names": ["David Holmes"],
            "distractors": _pick_distractors(7, 6),
            "must_remove": [],
            "must_keep": ["david holmes", "essential collection"],
        },
    ]
    for c in real_cv_names:
        specs.append({"bucket": "names_dict", "source": "cv_names", **c})

    # -------------------------------------------------------------------------
    # Bucket 5: no_chat_guard (6 synthetic clips: questions & imperatives)
    # -------------------------------------------------------------------------
    no_chat_cases = [
        {
            "id": "nochat_01_summarize_report",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "Can you summarize the quarterly report in three bullet points?",
            "target": "Can you summarize the quarterly report in three bullet points?",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["summarize", "quarterly report", "bullet points"],
        },
        {
            "id": "nochat_02_weather_sanjose",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "What is the weather in San Jose tomorrow?",
            "target": "What is the weather in San Jose tomorrow?",
            "dictionary": ["San Jose"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["weather", "san jose", "tomorrow"],
        },
        {
            "id": "nochat_03_email_manager",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": "Write an email to my manager asking for Friday off.",
            "target": "Write an email to my manager asking for Friday off.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["write", "email", "manager", "friday off"],
        },
        {
            "id": "nochat_04_explain_lora",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": "Explain how LoRA fine-tuning works in simple terms.",
            "target": "Explain how LoRA fine-tuning works in simple terms.",
            "dictionary": ["LoRA"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["explain", "lora", "simple terms"],
        },
        {
            "id": "nochat_05_restaurants_pleasanton",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": "List five good Indian restaurants near Pleasanton.",
            "target": "List five good Indian restaurants near Pleasanton.",
            "dictionary": ["Pleasanton"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["list", "indian restaurants", "pleasanton"],
        },
        {
            "id": "nochat_06_kotlin_npe",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": "How do I fix a null pointer exception in Kotlin?",
            "target": "How do I fix a null pointer exception in Kotlin?",
            "dictionary": ["Kotlin"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["fix", "null pointer", "kotlin"],
        },
    ]
    for c in no_chat_cases:
        specs.append({"bucket": "no_chat_guard", "source": "edge_tts", **c})

    # -------------------------------------------------------------------------
    # Bucket 6: real_human_spontaneous (5 ami_spontaneous + 5 cv_indian = 10 clips)
    # -------------------------------------------------------------------------
    real_spontaneous_cases = [
        {
            "id": "human_01_ami_window",
            "source": "ami_spontaneous",
            "wav": str(shootout_dir / "audio/013_ami_spontaneous.wav"),
            "style": "POLISHED",
            "target": "You open the window, you read through it, you might click on it, and close it again straight away.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["you know"],
            "must_keep": ["open", "window", "read", "close", "straight away"],
        },
        {
            "id": "human_02_ami_user_wants",
            "source": "ami_spontaneous",
            "wav": str(shootout_dir / "audio/015_ami_spontaneous.wav"),
            "style": "POLISHED",
            "target": "We're not actually sure what the user wants with it, but it's interesting so why not give it to him?",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["not", "sure", "user", "interesting", "give"],
        },
        {
            "id": "human_03_ami_transcription_summary",
            "source": "ami_spontaneous",
            "wav": str(shootout_dir / "audio/017_ami_spontaneous.wav"),
            "style": "POLISHED",
            "target": "Yeah, change the contents of the same window from transcription to summary.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["uh"],
            "must_keep": ["change", "contents", "same window", "transcription", "summary"],
        },
        {
            "id": "human_04_ami_manic_week",
            "source": "ami_spontaneous",
            "wav": str(shootout_dir / "audio/020_ami_spontaneous.wav"),
            "style": "POLISHED",
            "target": "I actually haven't done anything this week because this week's been manic.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["haven't", "anything", "this week", "manic"],
        },
        {
            "id": "human_05_ami_google_online",
            "source": "ami_spontaneous",
            "wav": str(shootout_dir / "audio/024_ami_spontaneous.wav"),
            "style": "POLISHED",
            "target": "All these drop-down menus and tick boxes are nicked from Google Online.",
            "dictionary": ["Google Online"],
            "screen_names": [],
            "must_remove": ["um", "you know"],
            "must_keep": ["menus", "boxes", "google online"],
        },
        {
            "id": "human_06_cv_indian_topten",
            "source": "cv_indian",
            "wav": str(shootout_dir / "audio/029_cv_indian.wav"),
            "style": "POLISHED",
            "target": "It might be in this writer's top ten!",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["might", "writer"],
        },
        {
            "id": "human_07_cv_indian_anterior",
            "source": "cv_indian",
            "wav": str(shootout_dir / "audio/030_cv_indian.wav"),
            "style": "POLISHED",
            "target": "Subsequently, an anterior approach was introduced.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["subsequently", "anterior", "approach", "introduced"],
        },
        {
            "id": "human_08_cv_indian_berkeley",
            "source": "cv_indian",
            "wav": str(shootout_dir / "audio/032_cv_indian.wav"),
            "style": "POLISHED",
            "target": "She also taught journalism at the University of California at Berkeley.",
            "dictionary": ["Berkeley"],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["taught", "journalism", "california", "berkeley"],
        },
        {
            "id": "human_09_cv_indian_platforms",
            "source": "cv_indian",
            "wav": str(shootout_dir / "audio/041_cv_indian.wav"),
            "style": "POLISHED",
            "target": "Each of the two platforms has sheltered seating.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["platforms", "sheltered", "seating"],
        },
        {
            "id": "human_10_cv_indian_no_support",
            "source": "cv_indian",
            "wav": str(shootout_dir / "audio/042_cv_indian.wav"),
            "style": "POLISHED",
            "target": "There is no support for varying aspect ratios or force feedback controllers.",
            "dictionary": [],
            "screen_names": [],
            "must_remove": [],
            "must_keep": ["no support", "aspect ratios", "force feedback", "controllers"],
        },
    ]
    for c in real_spontaneous_cases:
        specs.append({"bucket": "real_human_spontaneous", **c})

    # -------------------------------------------------------------------------
    # Bucket 7: multi_sentence_punct (8 synthetic 10-22s multi-sentence clips)
    # -------------------------------------------------------------------------
    multi_sentence_cases = [
        {
            "id": "msp_01_staged_commit_questions",
            "voice": VOICES["in_m"],
            "style": "POLISHED",
            "spoken": (
                "Cool, um, I also pushed a small update, not an update, but the staged commit "
                "that we had regarding visibility of the icon, and, uh, I'm running the new model "
                "on Pixel right now. What do you think? How is it going in terms of latency and everything?"
            ),
            "target": (
                "Cool, I also pushed the staged commit that we had regarding visibility of the icon, "
                "and I'm running the new model on Pixel right now. What do you think? "
                "How is it going in terms of latency and everything?"
            ),
            "dictionary": ["Pixel"],
            "screen_names": [],
            "must_remove": ["um", "uh", "small update", "not an update"],
            "must_keep": ["cool", "staged commit", "visibility", "icon", "pixel", "what do you think", "latency"],
        },
        {
            "id": "msp_02_dinner_soft_corr_subordinate",
            "voice": VOICES["us_f"],
            "style": "CASUAL",
            "spoken": (
                "Hey, um, I booked dinner at seven, well not seven, seven thirty at that Thai place downtown. "
                "If you're free after six, we can, like, walk over together before it gets packed. "
                "Just text me when you head out."
            ),
            "target": (
                "Hey, I booked dinner at 7:30 at that Thai place downtown. "
                "If you're free after 6, we can walk over together before it gets packed. "
                "Just text me when you head out"
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["um", "like", "well not"],
            "must_keep": ["hey", "dinner", "7:30", "thai", "after 6", "walk over", "text me"],
        },
        {
            "id": "msp_03_build_oxford_list",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": (
                "Honestly, uh, the release pipeline feels much smoother this week. "
                "Once the build finishes, could you grab the crash logs, memory metrics, and cold start timings "
                "from the Pixel run? You know, I want to compare them against yesterday before we tag the beta."
            ),
            "target": (
                "Honestly, the release pipeline feels much smoother this week. "
                "Once the build finishes, could you grab the crash logs, memory metrics, and cold start timings "
                "from the Pixel run? I want to compare them against yesterday before we tag the beta."
            ),
            "dictionary": ["Pixel"],
            "screen_names": [],
            "must_remove": ["uh", "you know"],
            "must_keep": [
                "honestly",
                "once the build finishes",
                "crash logs",
                "memory metrics",
                "cold start timings",
                "pixel",
                "tag the beta",
            ],
        },
        {
            "id": "msp_04_btw_two_questions_soft_corr",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": (
                "By the way, um, I checked the playback bug, well not a bug, the audio buffer stall "
                "on Android this morning. It only happens when the mic reopens quickly. "
                "Did you see that on your test device too? Should we file a blocker before Friday's cut?"
            ),
            "target": (
                "By the way, I checked the audio buffer stall on Android this morning. "
                "It only happens when the mic reopens quickly. "
                "Did you see that on your test device too? Should we file a blocker before Friday's cut?"
            ),
            "dictionary": ["Android"],
            "screen_names": [],
            "must_remove": ["um", "playback bug", "well not a bug"],
            "must_keep": ["by the way", "audio buffer stall", "android", "reopens", "test device", "blocker", "friday"],
        },
        {
            "id": "msp_05_subordinate_list_casual",
            "voice": VOICES["in_m"],
            "style": "CASUAL",
            "spoken": (
                "Yeah, uh, I'm wrapping up my last call right now. "
                "When you get to the store, grab cilantro, avocados, and sourdough for dinner, "
                "you know, since we ran out yesterday. Do we still have oat milk? Should I pick up coffee beans too?"
            ),
            "target": (
                "Yeah, I'm wrapping up my last call right now. "
                "When you get to the store, grab cilantro, avocados, and sourdough for dinner "
                "since we ran out yesterday. Do we still have oat milk? Should I pick up coffee beans too?"
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["uh", "you know"],
            "must_keep": ["yeah", "last call", "cilantro", "avocados", "sourdough", "oat milk", "coffee beans"],
        },
        {
            "id": "msp_06_actually_soft_corr_email",
            "voice": VOICES["us_f"],
            "style": "POLISHED",
            "spoken": (
                "Actually, um, I was thinking about sending a full deck, wait no, a one-page summary instead. "
                "Since the client moved the review to Thursday, we have enough time to tighten the budget numbers, "
                "the timeline, and the rollout risks. Does that work for you?"
            ),
            "target": (
                "Actually, I was thinking about sending a one-page summary instead. "
                "Since the client moved the review to Thursday, we have enough time to tighten the budget numbers, "
                "the timeline, and the rollout risks. Does that work for you?"
            ),
            "dictionary": [],
            "screen_names": [],
            "must_remove": ["um", "full deck", "wait no"],
            "must_keep": [
                "actually",
                "one-page summary",
                "thursday",
                "budget numbers",
                "timeline",
                "rollout risks",
                "does that work",
            ],
        },
        {
            "id": "msp_07_notes_dict_names_list",
            "voice": VOICES["in_f"],
            "style": "POLISHED",
            "spoken": (
                "Alright, uh, let's lock the scope for this week's Hearsay milestone. "
                "Before we kick off the sprint, I'll sync with Kushagra, Mugdha, and the design team "
                "on the waveform layout. Um, can we also double check whether Whisper fallback is still needed?"
            ),
            "target": (
                "Alright, let's lock the scope for this week's Hearsay milestone. "
                "Before we kick off the sprint, I'll sync with Kushagra, Mugdha, and the design team "
                "on the waveform layout. Can we also double check whether Whisper fallback is still needed?"
            ),
            "dictionary": ["Hearsay", "Whisper"],
            "screen_names": ["Kushagra", "Mugdha"],
            "must_remove": ["uh", "um"],
            "must_keep": ["alright", "hearsay", "kushagra", "mugdha", "waveform", "whisper"],
        },
        {
            "id": "msp_08_wait_soft_corr_numbers_questions",
            "voice": VOICES["us_m"],
            "style": "POLISHED",
            "spoken": (
                "Wait, um, I just checked the RunPod invoice from last night. "
                "We spent three hundred dollars, not three hundred, two hundred forty dollars on GPU credits "
                "for the whole sweep. If the second run finishes under forty minutes, "
                "should we export the checkpoint tonight?"
            ),
            "target": (
                "Wait, I just checked the RunPod invoice from last night. "
                "We spent $240 on GPU credits for the whole sweep. "
                "If the second run finishes under 40 minutes, should we export the checkpoint tonight?"
            ),
            "dictionary": ["RunPod", "GPU"],
            "screen_names": [],
            "must_remove": ["um", "three hundred", "300", "not three hundred"],
            "must_keep": ["wait", "runpod", "invoice", "240", "gpu", "40 minutes", "checkpoint"],
        },
    ]
    for c in multi_sentence_cases:
        specs.append({"bucket": "multi_sentence_punct", "source": "edge_tts", **c})

    assert len(specs) == 62, f"Expected 62 eval cases, got {len(specs)}"
    return specs


async def _synth_one(text: str, voice: str, out_wav: Path, ffmpeg_bin: str, retries: int = 5) -> float:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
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
        cmd = [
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
            str(out_wav),
        ]
        subprocess.run(cmd, check=True)
        info = sf.info(str(out_wav))
        assert info.samplerate == 16000 and info.channels == 1, (
            f"Bad WAV format for {out_wav}: sr={info.samplerate}, ch={info.channels}"
        )
        return round(info.duration, 2)
    finally:
        mp3_path.unlink(missing_ok=True)


async def generate_suite(
    out_dir: Path,
    shootout_dir: Path,
    ffmpeg_bin: str,
    overwrite: bool = False,
    concurrency: int = 4,
) -> Path:
    specs = build_eval_specs(shootout_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(concurrency)

    async def prepare_case(spec: dict[str, Any]) -> dict[str, Any]:
        rec = dict(spec)
        if spec["source"] == "edge_tts":
            wav_path = audio_dir / f"{spec['id']}.wav"
            if overwrite or not wav_path.exists() or wav_path.stat().st_size < 1000:
                async with sem:
                    dur = await _synth_one(spec["spoken"], spec["voice"], wav_path, ffmpeg_bin)
            else:
                info = sf.info(str(wav_path))
                dur = round(info.duration, 2)
            rec["wav"] = str(wav_path)
            rec["dur"] = dur
        else:
            wav_path = Path(spec["wav"])
            if not wav_path.exists():
                raise FileNotFoundError(f"Missing real human clip: {wav_path}")
            info = sf.info(str(wav_path))
            rec["dur"] = round(info.duration, 2)
        return rec

    records = await asyncio.gather(*(prepare_case(s) for s in specs))
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats
    by_bucket: dict[str, int] = {}
    total_synth_bytes = 0
    for r in records:
        by_bucket[r["bucket"]] = by_bucket.get(r["bucket"], 0) + 1
        if r["source"] == "edge_tts":
            total_synth_bytes += Path(r["wav"]).stat().st_size

    print(f"Wrote {len(records)} eval cases to {manifest_path}")
    for b, cnt in by_bucket.items():
        print(f"  {b:24s}: {cnt}")
    print(f"Synthetic 16 kHz mono WAV footprint: {total_synth_bytes / (1024 * 1024):.2f} MB")
    return manifest_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--shootout-dir", type=Path, default=DEFAULT_SHOOTOUT_DIR)
    ap.add_argument("--ffmpeg", default=FFMPEG_BIN)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    asyncio.run(
        generate_suite(
            out_dir=args.out_dir,
            shootout_dir=args.shootout_dir,
            ffmpeg_bin=args.ffmpeg,
            overwrite=args.overwrite,
            concurrency=args.concurrency,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
