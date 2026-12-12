#!/usr/bin/env python3
"""Step 3 (sandbox CPU): run the fine-tuned model through the bake-off harness (../finetuned_bakeoff/bakeoff.py: the app's
pipeline around hearsay_llm, eval45 + Kush's private real set) with the prompt it was trained on: CHATML_NO_THINK and
LlmCleaner.ZERO_SHOT_SYSTEM, zero-shot handling as the app does for Emberon (casual period trim).

  eval_ft.py --model hft=path.gguf [--spec hft=3,3] [--sets eval45,real] [--out DIR] [--tag _x]
  (BAKEOFF_DIR overrides where bakeoff.py and its private data/ live)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BAKEOFF = os.environ.get("BAKEOFF_DIR", os.path.join(HERE, "..", "finetuned_bakeoff"))
sys.path.insert(0, BAKEOFF)
import bakeoff as B  # noqa: E402
sys.path.insert(0, HERE)
from build_sft import SYSTEM  # noqa: E402

B.FORMATS["hft"] = (lambda st: B.chatml_sys(SYSTEM), B.chatml_turn, True)

if __name__ == "__main__":
    B.main()
