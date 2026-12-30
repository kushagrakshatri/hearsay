#!/usr/bin/env python3
"""Unit tests for Hearsay v4 real-speech eval gate and teacher-cleaned AMI dataset pipeline."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_train_dataset as btd  # noqa: E402
import eval_cleanup  # noqa: E402
import eval_v3_gate  # noqa: E402


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _chat_response(content: str) -> _FakeHTTPResponse:
    return _FakeHTTPResponse({"choices": [{"message": {"content": content}}]})


class TestOrdinalContainsPhrase(unittest.TestCase):
    def test_ordinal_matches_and_rejects_unrelated_numbers(self) -> None:
        self.assertTrue(
            eval_cleanup._contains_phrase("Book the flight for 12th March in the morning.", "12")
        )
        self.assertFalse(eval_cleanup._contains_phrase("Book 120 flights", "12"))
        self.assertTrue(eval_cleanup._contains_phrase("Meet on the 1st of May.", "1"))
        self.assertTrue(eval_cleanup._contains_phrase("Take the 2nd exit.", "2"))
        self.assertTrue(eval_cleanup._contains_phrase("Finished in 3rd place.", "3"))
        self.assertTrue(eval_cleanup._contains_phrase("Due on the 4th of July.", "4"))
        self.assertTrue(eval_cleanup._contains_phrase("Scheduled for the 21st.", "21"))
        self.assertTrue(eval_cleanup._contains_phrase("Born on the 22nd.", "22"))
        self.assertTrue(eval_cleanup._contains_phrase("Meeting on the 23rd.", "23"))
        self.assertFalse(eval_cleanup._contains_phrase("Room 210 is open.", "21"))
        self.assertFalse(eval_cleanup._contains_phrase("Call 1234 tomorrow.", "12"))
        # Direct match still works
        self.assertTrue(
            eval_cleanup._contains_phrase("Book the flight for March 12th in the morning.", "12th")
        )

    def test_score_case_restarts_05_march_date(self) -> None:
        case = {
            "id": "restarts_05_march_date",
            "bucket": "restarts",
            "target": "Book the flight for March 12th in the morning.",
            "must_remove": ["10th", "tenth", "i mean"],
            "must_keep": ["flight", "march", "12", "morning"],
        }
        sc = eval_cleanup.score_case(case, "Book the flight for 12th March in the morning.")
        self.assertTrue(sc["keep_ok"])
        self.assertEqual(sc["missing_keep"], [])
        self.assertTrue(sc["self_correction_ok"])


class TestEvalGateMetrics(unittest.TestCase):
    def test_summarize_real56_includes_word_weighted_wer(self) -> None:
        records = [
            {
                "id": "003_ami_short",
                "bucket": "ami_short",
                "ref": "MM MONDAY AFTERNOON",
                "hyp": "Mm what day of the n.",
                "wer": 5 / 3,
            },
            {
                "id": "001_cv_names",
                "bucket": "cv_names",
                "ref": "This is a much longer reference sentence with twelve perfectly matched words.",
                "hyp": "This is a much longer reference sentence with twelve perfectly matched words.",
                "wer": 0.0,
            },
        ]
        summary = eval_v3_gate.summarize_real56(records)
        self.assertIn("overall_wer", summary)
        self.assertIn("word_weighted_wer", summary)
        # Unweighted mean is heavily skewed (~0.8333), word-weighted is 5 / 15 = 0.3333
        self.assertAlmostEqual(summary["overall_wer"], round((5 / 3) / 2, 4), places=4)
        self.assertAlmostEqual(summary["word_weighted_wer"], round(5 / 15, 4), places=4)

    def test_user_eval_scorer_punct_and_fillers(self) -> None:
        records = [
            {
                "id": "c1",
                "target": "We should ship the new update tomorrow, and then monitor the logs carefully across all devices.",
                # >15 words, zero internal punctuation before final period, leaks 'um'
                "hyp": "We should ship the new update um tomorrow and then monitor the logs carefully across all devices.",
            },
            {
                "id": "c2",
                "target": "I think the latency is good now.",
                # mid-clause filler 'like' absent from target
                "hyp": "I think the latency is like good now.",
            },
            {
                "id": "c3",
                "target": "I like the app, and it runs fast.",
                # 'like' is legitimately in target -> NOT a filler leak
                "hyp": "I like the app, and it runs fast.",
            },
        ]
        res = eval_v3_gate.score_user_eval_records(records)
        self.assertEqual(res["n"], 3)
        self.assertEqual(res["long_clip_zero_punct_count"], 1)
        self.assertEqual(res["filler_leak_count"], 2)
        self.assertGreater(res["word_weighted_wer"], 0.0)
        self.assertGreater(res["mean_punct_f1"], 0.0)


class TestTeacherCleanupClient(unittest.TestCase):
    def test_valid_punctuated_output_accepted_and_cached(self) -> None:
        raw = (
            "SO UM WE SHOULD PROBABLY CHECK THE AUDIO PIPELINE BEFORE FRIDAY "
            "BECAUSE YOU KNOW LATENCY WAS SPIKING ON ANDROID"
        )
        cleaned_reply = (
            "So, we should probably check the audio pipeline before Friday, "
            "because latency was spiking on Android."
        )
        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "teacher_cache.jsonl"
            audit: dict = {}

            with mock.patch("urllib.request.urlopen", return_value=_chat_response(cleaned_reply)) as m_open:
                client = btd.TeacherCleanupClient(
                    url="http://127.0.0.1:8000/v1",
                    model="mock-teacher",
                    cache_path=cache_path,
                )
                out1, status1 = client.clean(raw, style="POLISHED", audit=audit)
                self.assertEqual(status1, "ok")
                self.assertEqual(out1, cleaned_reply)
                self.assertEqual(m_open.call_count, 1)

                # Second call on same instance hits memory cache without another HTTP call
                out2, status2 = client.clean(raw, style="POLISHED", audit=audit)
                self.assertEqual(status2, "cache_hit")
                self.assertEqual(out2, cleaned_reply)
                self.assertEqual(m_open.call_count, 1)

                # Fresh client instance loads JSONL cache and avoids HTTP call
                client2 = btd.TeacherCleanupClient(
                    url="http://127.0.0.1:8000/v1",
                    model="mock-teacher",
                    cache_path=cache_path,
                )
                out3, status3 = client2.clean(raw, style="POLISHED", audit=audit)
                self.assertEqual(status3, "cache_hit")
                self.assertEqual(out3, cleaned_reply)
                self.assertEqual(m_open.call_count, 1)
                self.assertEqual(client2.api_calls, 0)
                self.assertEqual(client2.cache_hits, 1)

    def test_hallucinated_and_negation_dropped_outputs_rejected(self) -> None:
        raw = "WE DO NOT WANT TO SHIP THIS RELEASE WITHOUT TESTING THE MICROPHONE FIRST"
        # 1. Negation dropped ('not' removed)
        dropped_neg = "We want to ship this release with testing the microphone first."
        # 2. Hallucinated extra content
        hallucinated = (
            "We do not want to ship this release without testing the microphone first, "
            "and also remember to deploy Kubernetes clusters to Mars with chocolate rockets."
        )
        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "teacher_cache.jsonl"
            audit: dict = {}
            client = btd.TeacherCleanupClient(
                url="http://127.0.0.1:8000/v1",
                model="mock-teacher",
                cache_path=cache_path,
            )

            with mock.patch("urllib.request.urlopen", return_value=_chat_response(dropped_neg)):
                out, status = client.clean(raw, style="POLISHED", audit=audit)
                self.assertIsNone(out)
                self.assertTrue(status.startswith("rejected_teacher_meaning"))
                self.assertEqual(audit.get("rejected_teacher_meaning"), 1)

            with mock.patch("urllib.request.urlopen", return_value=_chat_response(hallucinated)):
                out2, status2 = client.clean(raw, style="POLISHED", audit=audit)
                self.assertIsNone(out2)
                self.assertTrue(status2.startswith("rejected_teacher_meaning"))
                self.assertEqual(audit.get("rejected_teacher_meaning"), 2)

            # Rejected outputs must NOT be written to cache
            self.assertFalse(cache_path.exists())

    def test_long_zero_internal_punct_rejected_after_retry(self) -> None:
        raw = (
            "WE WERE TALKING ABOUT THE NEW DESIGN FOR THE REMOTE CONTROL AND "
            "WE DECIDED TO KEEP THE BUTTONS SIMPLE FOR EVERYONE"
        )
        unpunctuated = (
            "We were talking about the new design for the remote control and "
            "we decided to keep the buttons simple for everyone."
        )
        self.assertGreater(len(unpunctuated.split()), 15)
        self.assertFalse(btd.has_adequate_internal_punctuation(unpunctuated))

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "teacher_cache.jsonl"
            audit: dict = {}
            client = btd.TeacherCleanupClient(
                url="http://127.0.0.1:8000/v1",
                model="mock-teacher",
                cache_path=cache_path,
            )
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=[_chat_response(unpunctuated), _chat_response(unpunctuated)],
            ) as m_open:
                out, status = client.clean(raw, style="POLISHED", audit=audit)
                self.assertIsNone(out)
                self.assertEqual(status, "rejected_teacher_no_punct")
                self.assertEqual(audit.get("rejected_teacher_no_punct"), 1)
                # Verified retry-once behavior (initial call + 1 retry = 2 calls)
                self.assertEqual(m_open.call_count, 2)

    def test_teacher_defaults_and_system_prompt_fillers(self) -> None:
        self.assertEqual(
            btd.DEFAULT_TEACHER_URL,
            "https://inference-api.nousresearch.com/v1/chat/completions",
        )
        self.assertEqual(btd.DEFAULT_TEACHER_MODEL, "anthropic/claude-sonnet-5.6")
        prompt = btd.build_teacher_system_prompt("POLISHED")
        self.assertIn("I mean", prompt)
        self.assertIn("sort of", prompt)
        self.assertIn("kind of", prompt)

    def test_passes_meaning_preservation_stuttered_vs_dropped_negation(self) -> None:
        # Stuttered/restarted negation ("we don't we're not" -> "We're not") preserves polarity
        self.assertEqual(
            btd.passes_meaning_preservation(
                "WE DON'T WE'RE NOT ACTUALLY SURE WHAT THE USER WANTS",
                "We're not actually sure what the user wants.",
            ),
            (True, "ok"),
        )
        # Single negation dropped completely must still fail dropped_negation
        ok, reason = btd.passes_meaning_preservation(
            "We don't want that at all",
            "We want that at all.",
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("dropped_negation:"), reason)
        # Dropping main clause negation while only 'without' remains must still fail
        ok2, reason2 = btd.passes_meaning_preservation(
            "WE DO NOT WANT TO SHIP THIS RELEASE WITHOUT TESTING THE MICROPHONE FIRST",
            "We want to ship this release without testing the microphone first.",
        )
        self.assertFalse(ok2)
        self.assertTrue(reason2.startswith("dropped_negation:"), reason2)


class TestVerbatimAnchorAndHFTeacherRouting(unittest.TestCase):
    def test_local_verbatim_anchor_has_zero_ami_rows(self) -> None:
        if not btd.DEFAULT_SHOOTOUT_JSON.exists():
            self.skipTest("Local shootout manifest not available")
        guard = btd.EvalOverlapGuard(btd.DEFAULT_EVAL_MANIFEST)
        audit = {
            "rejected_eval_overlap": 0,
            "rejected_duration": 0,
            "rejected_meaning_filter": {},
        }
        with tempfile.TemporaryDirectory() as td:
            rows = btd.build_real_rows_local(
                clean_count=10,
                verbatim_count=8,
                out_audio_dir=Path(td),
                shootout_json=btd.DEFAULT_SHOOTOUT_JSON,
                overlap_guard=guard,
                ffmpeg_bin=btd.FFMPEG_BIN,
                dry_run=True,
                audit=audit,
                seed=42,
            )
        verb_rows = [r for r in rows if r["category"] == "verbatim_anchor"]
        self.assertGreater(len(verb_rows), 0)
        for r in verb_rows:
            self.assertNotIn("ami", r["source"].lower())
            self.assertNotIn("ami", r["sub_category"].lower())
            self.assertFalse(r["target"].isupper())

    def test_hf_verbatim_anchor_100_percent_cv_and_no_unpunctuated_ami(self) -> None:
        ami_examples = [
            {
                "text": "SO UM WE SHOULD DEFINITELY CHECK THE REMOTE CONTROL DESIGN BEFORE FRIDAY BECAUSE USERS STRUGGLE WITH TINY BUTTONS",
                "audio": {"bytes": b"fake"},
            },
            {
                "text": "YEAH WE THINK THE BATTERY LIFE SHOULD LAST AT LEAST TWO WEEKS WITH NORMAL DAILY USAGE",
                "audio": {"bytes": b"fake"},
            },
        ]
        cv_examples = [
            {"sentence": "She visited Bengaluru and Pune last autumn.", "accent": "Indian English", "audio": {"bytes": b"fake"}},
            {"sentence": "The bridge across the river opened in May.", "accent": "US", "audio": {"bytes": b"fake"}},
            {"sentence": "Rohan reviewed the latest design notes carefully.", "accent": "South Asian", "audio": {"bytes": b"fake"}},
            {"sentence": "Clear punctuation makes dictation much easier to read.", "accent": "England", "audio": {"bytes": b"fake"}},
            {"sentence": "Please remind Vikram about the morning train.", "accent": "India", "audio": {"bytes": b"fake"}},
            {"sentence": "They packed extra jackets for the coastal drive.", "accent": "Canada", "audio": {"bytes": b"fake"}},
        ]

        class _FakeStream(list):
            def cast_column(self, col, spec):
                return self

        def fake_load_dataset(repo, *args, **kwargs):
            if "ami" in repo:
                return _FakeStream(ami_examples)
            return _FakeStream(cv_examples)

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = fake_load_dataset
        fake_datasets.Audio = lambda decode=False: None

        # Fake non-silent 3s audio array without requiring numpy
        class _FakeArr:
            def __len__(self) -> int:
                return 48000

            def __pow__(self, power: int) -> "_FakeArr":
                return self

        fake_np = types.SimpleNamespace(
            sqrt=lambda x: 0.1,
            mean=lambda x: 0.01,
        )

        guard = btd.EvalOverlapGuard(btd.DEFAULT_EVAL_MANIFEST)
        audit: dict = {
            "rejected_eval_overlap": 0,
            "rejected_duration": 0,
            "rejected_teacher_no_punct": 0,
            "rejected_teacher_meaning": 0,
            "rejected_meaning_filter": {},
        }

        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch.dict(sys.modules, {"datasets": fake_datasets}),
                mock.patch.object(btd, "_decode_hf_audio", return_value=(_FakeArr(), 16000)),
                mock.patch.object(btd, "np", fake_np),
            ):
                # 1. With teacher_client=None (--teacher-mode off), emits warning and ZERO AMI rows
                rows_off = btd.build_real_rows_hf(
                    clean_count=2,
                    verbatim_count=2,
                    out_audio_dir=Path(td),
                    overlap_guard=guard,
                    ffmpeg_bin=btd.FFMPEG_BIN,
                    dry_run=True,
                    audit=audit,
                    seed=42,
                    teacher_client=None,
                )
                self.assertIn("teacher_warning", audit)
                self.assertFalse(any("ami" in r["source"] for r in rows_off))
                verb_off = [r for r in rows_off if r["category"] == "verbatim_anchor"]
                self.assertEqual(len(verb_off), 2)
                self.assertTrue(all(r["source"] == "hf_common_voice_17" for r in verb_off))

                # 2. With mocked teacher_client, AMI clean row is punctuated and verbatim_anchor is STILL 100% CV
                teacher_reply = (
                    "So, we should definitely check the remote control design before Friday, "
                    "because users struggle with tiny buttons."
                )
                with mock.patch("urllib.request.urlopen", return_value=_chat_response(teacher_reply)):
                    client = btd.TeacherCleanupClient(
                        url="http://127.0.0.1:8000/v1",
                        model="mock-teacher",
                        cache_path=Path(td) / "cache.jsonl",
                    )
                    rows_on = btd.build_real_rows_hf(
                        clean_count=2,
                        verbatim_count=2,
                        out_audio_dir=Path(td),
                        overlap_guard=guard,
                        ffmpeg_bin=btd.FFMPEG_BIN,
                        dry_run=True,
                        audit=audit,
                        seed=42,
                        teacher_client=client,
                    )
                ami_clean = [r for r in rows_on if r["category"] == "real_clean_ami"]
                self.assertEqual(len(ami_clean), 1)
                self.assertTrue(btd.has_adequate_internal_punctuation(ami_clean[0]["target"]))
                verb_on = [r for r in rows_on if r["category"] == "verbatim_anchor"]
                self.assertEqual(len(verb_on), 2)
                self.assertTrue(all(r["source"] == "hf_common_voice_17" for r in verb_on))
                self.assertFalse(any("ami" in r["sub_category"] for r in verb_on))


class TestSyntheticSpecsV4(unittest.TestCase):
    def test_restart_templates_digits_and_zero_eval_overlap(self) -> None:
        guard = btd.EvalOverlapGuard(btd.DEFAULT_EVAL_MANIFEST)
        specs = btd.make_synthetic_specs(count=600, seed=42, overlap_guard=guard)
        self.assertEqual(len(specs), 600)

        # Verify zero overlap with eval manifest
        for sp in specs:
            self.assertFalse(guard.overlaps_text(sp["target"]), f"Eval overlap in target: {sp['target']}")
            self.assertFalse(guard.overlaps_text(sp["spoken"]), f"Eval overlap in spoken: {sp['spoken']}")

        restarts_exp = [s for s in specs if s["sub_category"] == "restarts_explicit"]
        self.assertGreater(len(restarts_exp), 20)

        # 1. Inline "sorry" slot-fixes WITHOUT trailing comma after "sorry" (e.g. "Rohan, sorry Priya,")
        inline_sorry = [
            s for s in restarts_exp
            if ", sorry " in s["spoken"] and ", sorry," not in s["spoken"]
        ]
        self.assertGreater(len(inline_sorry), 0, "Expected inline ', sorry <replacement>' slot-fix specs")
        for s in inline_sorry:
            self.assertNotIn("sorry", s["target"].lower())

        # 2. Full-clause "scratch that" drops (entire first clause dropped)
        scratch_drops = [
            s for s in restarts_exp
            if "scratch that" in s["spoken"].lower()
            and s["target"].lower().startswith("let's ")
        ]
        self.assertGreater(len(scratch_drops), 0, "Expected full-clause 'scratch that' discard specs")
        for s in scratch_drops:
            self.assertNotIn("scratch that", s["target"].lower())
            self.assertNotIn("i think we should", s["target"].lower())
            self.assertNotIn("we could deploy", s["target"].lower())

        # 3. Spoken multi-digit number conversions ("one fifty nine pounds" -> "159 pounds", "one oh four" -> "104")
        num_specs = [s for s in specs if s["category"] == "numbers_digits"]
        self.assertGreaterEqual(len(num_specs), 50)  # ~5.0/52.0 * 600 ~= 58
        has_spoken_pounds = any(
            "pounds" in s["spoken"].lower() and any(ch.isdigit() for ch in s["target"])
            for s in num_specs
        )
        has_spoken_build_oh = any(
            " oh " in s["spoken"].lower() and "build " in s["target"].lower()
            for s in num_specs
        )
        self.assertTrue(has_spoken_pounds, "Expected spoken multi-digit pounds -> digits conversion")
        self.assertTrue(has_spoken_build_oh, "Expected spoken 'build X oh Y' -> digits conversion")


if __name__ == "__main__":
    unittest.main()
