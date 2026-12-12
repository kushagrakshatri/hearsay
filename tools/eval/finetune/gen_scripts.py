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
LENGTHS = {"short": ["3-12 words"], "restart": ["12-30 words", "30-60 words", "60-110 words"],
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
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    mix = {"restart": 0.36, "clean": 0.24, "general": 0.25, "short": 0.15}
    js = jobs(a.n, mix, a.seed)
    llm = LLM(a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.92, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.95, top_p=0.95, max_tokens=2600, seed=a.seed)
    rnd = random.Random(a.seed + 1)
    def spec(kind):
        return KIND_SPECS[kind].format(**{k: "; ".join(f'"{x}"' for x in rnd.sample(v, 2)) for k, v in BANK.items()})
    msgs = [[{"role": "user", "content": PROMPT.format(spec=spec(j["kind"]), **j)}] for j in js]
    res = llm.chat(msgs, sp)
    k = 0
    with open(a.out, "w") as f:
        for j, r in zip(js, res):
            for x in parse(r.outputs[0].text):
                sp_ = re.sub(r"\s+", " ", x["spoken"]).strip()
                if not sp_ or len(sp_.split()) > 160: continue
                f.write(json.dumps(dict(id=f"g{k:05d}", kind=j["kind"], register=j["register"], length=j["length"],
                                        spoken=sp_, intended=x["intended"].strip()), ensure_ascii=False) + "\n")
                k += 1
    print("scripts", k)


if __name__ == "__main__":
    main()
