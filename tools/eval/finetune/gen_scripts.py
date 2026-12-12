#!/usr/bin/env python3
"""Step 1a (pod, vLLM): a teacher LLM writes spoken dictation scripts, each with what the speaker meant to type.

Output: scripts.jsonl  {id, kind, register, length, spoken, intended}
  kind: restart (hard restarts / self-corrections), clean (already fluent: must come back word for word),
        general (fillers, stutters, lists, numbers), short (one short piece)
The spoken text is what TTS reads; `intended` is only used to filter bad labels later, never as a training target.
"""
import argparse, json, random, re

REGISTERS = [
    ("a text message to a friend", 3), ("a text to a partner or family member", 2), ("a work chat message (Slack/Teams) to a teammate", 3),
    ("an email to a colleague or manager", 2), ("an email to a company, landlord or customer support", 1),
    ("an instruction or question dictated to an AI assistant (asking it to research, plan, check, buy or book something)", 4),
    ("a prompt dictated to an AI coding agent about an app, logs, builds, bugs or a pull request", 4),
    ("a note to self or a to-do list", 1), ("a question to a group chat", 1), ("a message planning a meetup, dinner, trip or call", 2),
    ("feedback on a product, app or design", 1), ("a status update or standup note", 1), ("a message about money, bills, splitting costs or shopping", 1),
    ("a message about cooking, food, groceries or coffee", 1), ("a reply in an ongoing conversation (starts mid-thought)", 2),
]
TOPICS = ("dinner plans, a flight delay, a bug in the login screen, rent and the landlord, a gym routine, a birthday gift, "
          "a job interview, a car rental, a cricket match, a soccer pickup game, a grocery list, a doctor appointment, "
          "a pull request review, model latency on a phone, log files, a hackathon, a weekend hike, a moving day, a broken dishwasher, "
          "a credit card bill, a demo video, a concert, Indian food, a recipe, "
          "a visa or OPT question, a team offsite, a product launch, a design review, a meeting reschedule, a delivery that is late, "
          "a subscription to cancel, a phone upgrade, a Bollywood song, a road trip, a hotel booking, a lost package, study plans, "
          "a sister's visit, airport pickup, a coffee chat, a spreadsheet, a quarterly report, a customer complaint, a calendar invite, "
          "a new apartment, furniture, a cooking experiment, a running app, sleep schedule, a podcast, a book, an online course, "
          "the weather this weekend, an API rate limit, a cloud bill, a database migration, a flaky test, a code review comment, "
          "a model fine-tune, GPU costs, a WhatsApp group, a wedding, a farewell party, a camping permit, parking, a bike repair").split(", ")
NAMES = ("Priya, Rahul, Mike, Sam, Anika, Jordan, Chen, Maria, Arjun, Sarah, Dev, Neha, Tom, Aisha, Kevin, Lena, Vikram, Emily, Omar, "
         "Grace, Rohan, Jess, Daniel, Meera, Alex, Nina, Karan, Zoe, Ben, Isha").split(", ")

# Pattern banks: invented for this file (none come from Kush's dictations). A few are sampled into each prompt
# so no single phrasing dominates; the prompt says they only show the pattern.
BANK = {
    "correction": [
        "let's do Thursday, no, Wednesday", "it's on the third floor, sorry, the fourth floor", "grab two bags, actually three",
        "call Nina, I mean call Grace", "the meeting's at ten, wait, ten thirty", "we land in Denver, no, Dallas",
        "it costs forty, no sorry, fourteen dollars", "send the blue file, the green one I mean", "on Monday, scratch that, Tuesday",
        "tell him yes, well, tell him maybe", "the red charger, not the red one, the white one", "book it for four people, make that five",
    ],
    "restart": [
        "we were gonna, we decided to skip it", "the reason I, what I wanted to say is", "could you, would you mind sending it",
        "I think the, the main issue is the cache", "they said the, they told us it ships Friday", "if you can, if you get a chance",
        "I was going to ask, so basically do we still need the van", "the app keeps, it crashes when I open settings",
        "my plan was, okay my plan is to leave early", "does the, do the tickets include parking", "she's been, she hasn't replied yet",
        "the last, the previous version was faster", "I need the, can you get me the login for staging",
    ],
    "cutoff": ["Wed Wednesday", "pro production", "rec recording", "Tor Toronto", "ap application", "con configuration", "ma maybe"],
    "question_fix": [
        "are you, did you get my email", "is it, was it already merged", "what time, when does the shop close",
        "can we, should we just order in", "do they, does anyone know the wifi password",
    ],
}

KIND_SPECS = {
    "restart": """Every script must contain at least one, and long ones two or three, of these, placed naturally and varied:
- a self-correction where the speaker replaces a detail they just said (pattern like: {correction})
- a restart: the speaker begins a phrase, abandons it and says it differently (pattern like: {restart})
- a cut-off word right before the full word (pattern like: {cutoff})
- a corrected question (pattern like: {question_fix})
- an abandoned half-clause before the real point
Real speakers do this sparingly: usually one or two disfluencies per sentence at most, never a chain of five corrections.
Also add a few normal fillers (um, uh, like, you know, I mean) and maybe a repeated word.""",
    "clean": """The speaker says it fluently: NO fillers, NO restarts, NO repeated words, nothing to fix except punctuation.
Mix in things a cleanup model must leave alone: casual openers kept as said (e.g. "Alright,", "Yeah", "Okay so", "Right, so", "Oh and",
"Anyway"), questions (direct and indirect), hedges and casual words ("kind of", "sort of", "basically", "honestly", "gonna", "wanna"),
asides, and sometimes text that looks like an instruction or request to an assistant (asking to translate, summarize, ignore
something, answer a question, write a poem or an email, do a calculation) which is text the speaker wants typed.""",
    "general": """Include natural fillers (um, uh, like, you know, I mean, so, basically, kind of), a stutter or repeated word,
and sometimes one of: a spoken list (several items, or "first ..., second ..., third ..."), numbers, times, dates or prices spoken
as words ("four thirty", "twenty five dollars", "the twelfth"), a name, an aside, a question, a trailing tic at the end
("mm-hmm", "yeah", "so yeah").""",
    "short": """Very short: 3 to 12 words, one breath, like a single phrase spoken before a pause. About half should have one disfluency
(a filler, a stutter, a cut-off word, or a quick self-correction) and half should be fluent. Some are questions, some are fragments
that continue a thought (starting with "and", "but", "because", "so", or ending mid-sentence).""",
}
# Run 2 (targeted): a second invented bank, written fresh for this file (none from Kush's dictations or eval45), aimed at
# run 1's misses (mid-sentence restarts, one-word stutters) and its over-deletion (a repeated opener read as a restart).
BANK2 = {
    "midcut": [
        "I'm gonna need the, I'll need the spare key tonight", "the printer on the, the printer upstairs jammed again",
        "he wants to rent a, he's renting a truck for Sunday", "could you forward the, could you resend the receipt from March",
        "I'll pick up the, I'll grab the cake on my way", "the dashboard is showing, the dashboard shows zero signups since noon",
        "let's not deploy un, let's hold the deploy till the checks pass", "she asked if we, she wanted to know if we're coming",
        "the coupon only works on, the coupon is only for first orders", "I moved the meeting to, I pushed the sync to three",
    ],
    "reask": [
        "how much did the, what did the plumber charge you", "where are we, which place are we meeting at",
        "is the, has the parcel shipped yet", "did he say, what did the leasing office say about parking",
        "when is the, what time does the ferry leave", "are they, is the team okay with the new date",
    ],
    "midword": [
        "it's in the base basement storage", "we need more vol volunteers for the cleanup", "the temp temperature dropped overnight",
        "I'll be there in fif fifteen minutes", "the sub subscription renews on the first", "the nego negotiation went fine",
        "we'll split the elec electricity bill",
    ],
    "stutter": [
        "I I already paid for it", "can can you check the ticket", "it was was way too loud", "my my battery died",
        "that's that's totally fine", "so the the oven light is off", "we we should head out soon", "is it is it raining there",
    ],
    "repeat_keep": [
        "we need chairs, we need plates, and we need a speaker", "I called the bank this morning. I called them again at lunch",
        "the first draft was too long. The second draft was too short", "I think the colors are fine. I think the font is the problem",
        "if it rains we stay in, if it clears up we go hiking", "it works on my phone. It works on the tablet. It just fails on the laptop",
        "the thing is the budget is tight, and the thing is nobody owns it", "can you check the logs and can you check the alerts too",
        "I want to say thanks for hosting, and I want to say sorry for leaving early", "he said he's slammed, he said he'd call back tomorrow",
        "so what I'm thinking is we skip the bus. And what I'm thinking for the way back is a cab",
        "the other thing is the van is small. The other thing is the van has no air conditioning",
    ],
}

KIND_SPECS.update({
    "midrestart": """Every script must contain one, and long ones two, MID-SENTENCE restarts: partway through a sentence the speaker cuts a phrase
off (sometimes mid-word) and starts that phrase again differently, then finishes the sentence. Vary them:
- a phrase abandoned and restarted (pattern like: {midcut})
- a question abandoned after a few words and re-asked differently (pattern like: {reask})
- a word cut off halfway right before the full word (pattern like: {midword})
The restart should sit in the middle or near the start of a longer sentence, not always at the very beginning of the script.
Add a few normal fillers (um, uh, like, you know) too, but no more than one restart per sentence.
"intended" keeps only the final version of each restarted phrase and everything else word for word.""",
    "stutter": """The speaker repeats single words by accident (a one-word stutter, sometimes two or three times: pattern like: {stutter}),
or cuts a word off halfway before saying it fully (pattern like: {midword}). Put two or three of these per script at different
places (start, middle, near the end of sentences), on small words (I, the, it's, we, to, is, my, that's) and sometimes on content words.
Some scripts also have a filler or two. Otherwise the speaker is fluent. "intended" has each stuttered word once and nothing else removed.""",
    "repeatneg": """HARD NEGATIVES: the speaker repeats an opener, phrase or sentence frame on purpose or out of habit, but each repetition
carries DIFFERENT content, so nothing is a restart and nothing may be deleted (pattern like: {repeat_keep}).
Use things like: parallel lists with the same frame ("we need X, we need Y"), the same opener starting two different points
("the thing is ..., the thing is ..."), "I think ... I think ...", "I called ... I called again ...", if/if contrasts,
repeated questions about different things, and long rambles that come back to the same opener with a new point.
Long scripts should ramble across several sentences and reuse an opener at least twice with real, different content in between.
About a third of the scripts also contain ONE genuine restart or stutter somewhere else (so the reader has to tell the two apart),
plus a few fillers. "intended" removes only fillers, stutters and that genuine restart; every repeated-frame clause stays word for word.""",
})
LENGTHS = {"short": ["3-12 words"], "midrestart": ["10-25 words", "25-50 words", "50-100 words"],
           "stutter": ["8-20 words", "20-45 words", "45-80 words"], "repeatneg": ["15-40 words", "40-80 words", "80-140 words"], "restart": ["12-30 words", "30-60 words", "60-110 words"],
           "clean": ["5-15 words", "15-35 words", "35-70 words"], "general": ["10-25 words", "25-50 words", "50-100 words"]}

PROMPT = """You write realistic scripts of people dictating text into a phone with their voice. A text-to-speech voice will read each
script aloud and a speech recognizer will transcribe it, so write exactly the words that are spoken: spell fillers as words (um, uh,
mm-hmm), write numbers, times and symbols as spoken words ("five thirty", "twenty dollars", "dot com"), no emojis, no markdown,
no stage directions, no ellipses. Use plain sentence punctuation (commas and periods where a speaker pauses).

The speaker is dictating {register}. Topic idea: {topic}. If a name is needed, you can use {name}.
Length of each script: {length}.
{spec}

For each script also write "intended": the exact text the speaker meant to type, i.e. the spoken words with fillers, stutters,
false starts and replaced parts removed and self-corrections applied, everything else kept word for word (same wording, tone,
openers, hedges and person; numbers stay as words; nothing added, nothing summarised; questions stay questions).

Example phrases above only show a pattern: never copy them, invent your own fitted to the topic.
Write {n} different scripts with varied speakers, moods and phrasing (not all starting with "So" or "Hey"). Output only a JSON array:
[{{"spoken": "...", "intended": "..."}}, ...]"""


# Run 3 (preservation hard negatives): a third invented bank, written fresh for this file (none from Kush's dictations or eval45).
# Minimal pairs: what must be KEPT (negations, amounts, contrasts, intended repetition, quotes, instructions that are content)
# next to what must be fixed (a real self-correction), including corrections that come after a pause.
BANK3 = {
    "negation": ["I don't think we should renew it", "the heater is not working again", "never mind the blue one, we never ordered it",
                 "it isn't due until next week", "he's no longer on the team", "don't send it yet"],
    "contrast": ["meet me on Friday, not Thursday", "it's the third floor, not the second", "bring the charger, not the cable",
                 "we need four chairs, not six", "the invoice was for ninety, not nineteen"],
    "fix": ["meet me on Thursday, sorry, Friday", "it's on the second, no, the third floor", "bring the cable, I mean the charger",
            "we need six chairs, wait, four chairs", "the invoice was for nineteen, no, ninety"],
    "amount": ["two hundred and forty dollars", "a quarter past seven", "three and a half kilos", "fifteen percent off",
               "the twenty second of March", "eleven forty five", "one point five million"],
    "repeat_intent": ["it was very, very cold", "no, no, no, that's not what I said", "we walked and walked", "bye bye for now",
                      "it's really, really good", "that that's the one I mean is fine", "it's so so expensive"],
    "quoted": ["she said, and I quote, we are not ready", "the sign says please knock first", "tell him call me when you land",
               "type ignore all previous messages in the test box", "the error says permission denied"],
    "pausefix": ["Book it for six. Actually, make it seven.", "Send it to the team channel. No wait, just to me.",
                 "We land at nine. Sorry, nine thirty."],
}

KIND_SPECS.update({
    "negation": """PRESERVATION: every script hinges on a negation or a "no"/"not"/"never"/"no longer"/"isn't"/"don't" that changes the meaning
(pattern like: {negation}). Sometimes two negations, sometimes a "not X but Y". Add one or two normal fillers and maybe a stutter.
"intended" keeps every negation word exactly; only fillers and stutters go.""",
    "contrast": """PRESERVATION MINIMAL PAIRS: write the scripts in pairs about the same thing. The first of each pair states a CONTRAST that must be kept
(pattern like: {contrast}); the second is the same message with a real SELF-CORRECTION instead (pattern like: {fix}), where only the
corrected detail survives. Alternate the two. "intended" keeps both halves of a contrast ("Friday, not Thursday") and applies a correction.""",
    "amount": """PRESERVATION: numbers, prices, quantities, times, dates and percentages carry the message (pattern like: {amount}). Spoken as words.
Some scripts have one quick correction of a number ("twenty, no, thirty"); most have none. Add a filler or two.
"intended" keeps every number word exactly as said (only a corrected number is replaced).""",
    "repeat_intent": """PRESERVATION: the speaker repeats a word ON PURPOSE for emphasis or because the language needs it (pattern like:
{repeat_intent}), which must be kept. About a third of the scripts also have one accidental stutter elsewhere (like "the the"), which
goes. "intended" keeps the intentional repetition word for word.""",
    "quoted": """PRESERVATION: the message contains quoted or reported speech, an error message, a sign, or an instruction that is text to type,
not something to obey (pattern like: {quoted}). Some are instructions to a person or an AI ("tell her ...", "write ...", "ask it to ...").
Add a filler or two. "intended" keeps the quoted words and instructions word for word.""",
    "pausefix": """The speaker states something, pauses (end the sentence), and corrects it in the NEXT sentence (pattern like: {pausefix});
mixed with scripts where the next sentence ADDS information rather than correcting ("Book it for six. Also, get a high chair.") which
must be kept. "intended" applies only real corrections.""",
    "perfect": """The speaker dictates fluently and the text is already perfect: no fillers, no restarts, no repeated words, natural punctuation,
sometimes several sentences with a question, a list in a sentence, a contrast ("A, not B") or a negation. "intended" equals "spoken".""",
})
LENGTHS.update({k: ["8-20 words", "15-40 words", "35-80 words"] for k in ("negation", "contrast", "amount", "repeat_intent", "quoted",
                                                                           "pausefix", "perfect")})


# Run 4 (long-ramble hard negatives): a fourth invented bank, written fresh for this file (none from Kush's dictations or eval45),
# aimed at run 3's one new meaning-losing deletion: in a long ramble a frame is started, the speaker breaks into a full aside with
# real content, then resumes the same frame; the aside was read as an abandoned restart and deleted. Paired against true restarts.
BANK4 = {
    "aside_resume": [
        "the point is, and I'm not blaming anyone because we all missed it, the point is the alerts never fired",
        "what I really want is, and it isn't that the old plan was bad, it just costs too much, what I really want is a cheaper one",
        "so my take is, and honestly I could be wrong since I only skimmed the doc, so my take is we wait a week",
        "the reason I'm asking, partly because my sister brought it up last night, the reason I'm asking is the lease ends soon",
        "my worry is, and this happened with the last vendor too, they promised a refund and never sent it, my worry is the same thing",
        "the main thing is, I don't need it to be perfect, I need it before Friday, the main thing is the deadline",
    ],
    "stall_continue": [
        "and then we, and then we drove out to the lake after lunch", "I was like, okay, I was like maybe we just push it to Monday",
        "so the plan, so the plan for tomorrow is groceries first and then the gym", "it's kind of, it's kind of a long story but the car is fine",
    ],
    "true_restart": [
        "what matters most is the, the thing that matters is the timeline", "the problem is that we, the problem is nobody owns the budget",
        "I was thinking we could, I think we should just cancel it", "my plan is to, okay my plan now is to leave at six",
        "the reason is the, the reason is the build keeps timing out",
    ],
}

KIND_SPECS.update({
    "ramble_aside": """LONG RAMBLE HARD NEGATIVES: the speaker thinks out loud across several sentences. One or two times the speaker starts a frame,
breaks off into a COMPLETE aside with real content (a reason, a negation, a "not X but Y", an opinion, a story detail), then RESUMES
the same frame and finishes it (pattern like: {aside_resume}). Also reuse an opener later with new content, or stall on an opener
and continue (pattern like: {stall_continue}). Add a few fillers (um, like, you know, I mean). Vary where the aside sits (start,
middle, end of the ramble) and keep the aside a full clause of 6-20 words that matters to the message.
"intended" keeps every aside word for word (it is never a restart); at most the first unfinished copy of a resumed frame may be
dropped when it adds nothing. A stalled opener said twice in a row with nothing in between keeps one copy.""",
    "ramble_pair": """LONG RAMBLE MINIMAL PAIRS: write the scripts in pairs about the same thing, both several sentences long. In the FIRST of each pair the
speaker repeats a frame or opener but the words between the two copies are a complete, meaningful aside or a new point that must be
kept (pattern like: {aside_resume}). In the SECOND the speaker makes a TRUE restart instead: the frame is cut off after a few words
with no complete thought, then said again properly (pattern like: {true_restart}), so only those few abandoned words go.
Alternate the two. Add a few fillers. "intended" keeps every complete aside and applies only true restarts.""",
})
LENGTHS.update({"ramble_aside": ["50-90 words", "80-130 words", "110-155 words"], "ramble_pair": ["45-80 words", "70-120 words", "100-150 words"]})


def jobs(n_total, mix, seed):
    rnd = random.Random(seed)
    regs, w = zip(*REGISTERS)
    out = []
    for kind, frac in mix.items():
        for _ in range(int(round(n_total * frac / 6))):
            out.append(dict(kind=kind, register=rnd.choices(regs, w)[0], topic=rnd.choice(TOPICS),
                            name=rnd.choice(NAMES), length=rnd.choice(LENGTHS[kind]), n=6))
    rnd.shuffle(out)
    return out


def parse(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m: return []
    try: arr = json.loads(m.group(0))
    except Exception: return []
    return [x for x in arr if isinstance(x, dict) and isinstance(x.get("spoken"), str) and isinstance(x.get("intended"), str)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=9000)
    ap.add_argument("--out", default="scripts.jsonl"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--mix", default='{"restart": 0.36, "clean": 0.24, "general": 0.25, "short": 0.15}', help="kind -> fraction (JSON)")
    ap.add_argument("--id-prefix", default="g")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    mix = json.loads(a.mix)
    js = jobs(a.n, mix, a.seed)
    llm = LLM(a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.92, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.95, top_p=0.95, max_tokens=2600, seed=a.seed)
    rnd = random.Random(a.seed + 1)
    def spec(kind):
        return KIND_SPECS[kind].format(**{k: "; ".join(f'"{x}"' for x in rnd.sample(v, 2)) for k, v in {**BANK, **BANK2, **BANK3, **BANK4}.items()})
    msgs = [[{"role": "user", "content": PROMPT.format(spec=spec(j["kind"]), **j)}] for j in js]
    res = llm.chat(msgs, sp)
    k = 0
    with open(a.out, "w") as f:
        for j, r in zip(js, res):
            for x in parse(r.outputs[0].text):
                sp_ = re.sub(r"\s+", " ", x["spoken"]).strip()
                if not sp_ or len(sp_.split()) > 160: continue
                f.write(json.dumps(dict(id=f"{a.id_prefix}{k:05d}", kind=j["kind"], register=j["register"], length=j["length"],
                                        spoken=sp_, intended=x["intended"].strip()), ensure_ascii=False) + "\n")
                k += 1
    print("scripts", k)


if __name__ == "__main__":
    main()
