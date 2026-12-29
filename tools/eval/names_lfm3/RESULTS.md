# LFM3-Audio-2B cleanup v2 (Q4_0): does the vocab line work? (Dec 28, 2026)

Setup: llama.cpp cbaade7 llama-mtmd-cli on CPU, temp 0, the app's CASUAL prompt (run.sh), with and without
the dictionary line ("spell them exactly like this if spoken: BotArk, Hark, AGY, Mugdha, BART, Hermes").
Clips: the real test-114 sentences that were misheard (clips.txt), edge-tts en-US Andrew + en-IN Prabhat, 11 clips.

Names right (exact spelling): without vocab 3/17, with vocab 12/17. Raw outputs: ab.txt.
- Fixed by the line: BotArk (BadArc/BotArc), Hark (Park), AGY (AGI), Mugdha (Mukta/Mudda), Hermes (Harms).
- Still wrong with the line: "Bart" casing for BART (3/4; the app's dictionary pass restores casing), "Mugda" once.
- One false swap: en-IN "Arv" -> "Hermes" where Hark was said (two h-names in the list).

Takeaway: the model honours the prompt vocab. Phone misses were names that weren't in the dictionary or on screen,
so the fix is getting names into the dictionary (learning from fixes) and logging what reached the prompt.
