#!/usr/bin/env python3
"""Run 3, step 1a (pod, vLLM): fictional personal dictionaries, then dictation scripts that use their terms.

  gen_vocab.py --model M --users 420 --out-dicts dicts.jsonl --out scripts_v.jsonl [--seed 31]

1. dicts: an LLM invents one fictional speaker per job (persona + 24 entries: people's names, at least half of them Indian,
   companies/products, technical terms, acronyms, project codenames, places). Each entry has `term` (exact spelling),
   `type`, `soundalike` (an everyday word or phrase that sounds like it, may be empty) and `confusable` (another entry in the
   list that sounds alike, may be empty). Everything is invented here; nothing comes from Kush's dictionaries or dictations.
2. scripts: per speaker, jobs of 6 scripts in one of these kinds (`vkind`):
   use        uses 1-3 of the speaker's terms naturally (becomes "misrecognized, fix it" or "recognized, keep it" after ASR)
   soundalike uses an entry's everyday sound-alike phrase in its ordinary meaning and no entry at all (must NOT substitute)
   none       uses no entry (candidates shown to the model will all be irrelevant)
   compete    uses one entry of a confusable pair, never the other (both shown as candidates)
   compete_none (run 4) the everyday sound-alike of an entry that has a confusable; neither entry is said (both shown)
   restart    a self-correction or restart that involves the terms ("send it to A, sorry, B"; "can you ping A, can you call A")
Output scripts_v.jsonl: {id, kind: "vocab", vkind, user, terms_used, spoken, intended, register, length}. TTS reads `spoken`
(the term's own spelling, so the recognizer's mistakes on it are real), `intended` is the ground truth for the entity spans.
"""
import argparse, json, random, re
from gen_scripts import REGISTERS, TOPICS, parse

DICT_PROMPT = """Invent a fictional person who dictates text messages, emails and AI prompts by voice, and the personal dictionary
their voice-typing app keeps: words and names the speech recognizer is likely to get wrong.

Persona hint: {persona}. Make everything fictional and specific (no famous people; companies and products may be invented,
plus at most three well-known tech products).

Write exactly {n} entries:
- {n_people} people's names (first names, full names or nicknames): about {indian} of them Indian names (Hindi, Marathi, Tamil,
  Telugu, Bengali, Gujarati, Punjabi, Kannada, Malayalam origins, varied and not only the most common ones), the rest from varied
  origins (Chinese, Korean, Spanish, Arabic, Nigerian, Irish, Vietnamese, Persian, ...)
- the rest: company or product names, technical terms, libraries or tools, acronyms, internal project codenames, places
  (streets, neighborhoods, restaurants, cafes), team or channel names. Use unusual spellings, camel case and compounds where
  natural (like "DataBricks-style" invented names, "Kafkaesque" style terms), but each must be something a person really types.
At least 3 pairs of entries must sound alike or nearly alike (two similar names, or a name and a product).

For each entry give:
 "term": the exact spelling the person wants typed,
 "type": person | company | product | tech | acronym | project | place | other,
 "soundalike": an everyday English word or short phrase that sounds similar to the term but means something ordinary
   (for example a name like "Mugdha" sounds like "mug the"), or "" if nothing natural fits,
 "confusable": the term of ANOTHER entry in this list that sounds alike, or "".
Output only JSON: {{"persona": "one line", "entries": [{{"term": "...", "type": "...", "soundalike": "...", "confusable": "..."}}, ...]}}"""

PERSONAS = ["a backend engineer at a startup", "a product manager at a fintech company", "a grad student in machine learning",
            "a nurse working shifts", "a small restaurant owner", "a data scientist at a retail company", "a mobile app developer",
            "an IT consultant", "a real estate agent", "a high school teacher", "a DevOps engineer", "a startup founder",
            "a hardware engineer", "a marketing lead", "a medical resident", "a cricket club organizer", "a freelance designer",
            "a security researcher", "a supply chain analyst", "a lawyer at a small firm", "a PhD student in biology",
            "an engineering manager", "a game developer", "a sales engineer", "a recruiter at a tech company",
            "a research scientist working on speech models", "a finance analyst", "a pharmacist", "a wedding planner",
            "a college student in computer science", "a cloud architect", "a QA engineer", "a hospital administrator"]

SCRIPT_PROMPT = """You write realistic scripts of a person dictating text into a phone with their voice. A text-to-speech voice
reads each script aloud and a speech recognizer transcribes it, so write exactly the spoken words: spell fillers as words (um, uh),
numbers, times and symbols as spoken words ("five thirty", "dot com"), no emojis, no markdown, no ellipses. Plain sentence
punctuation (commas and periods where a speaker pauses).

The speaker is {persona}. Their personal words: {dictionary}.
They are dictating {register}. Topic idea: {topic}. Length of each script: {length}.
{spec}
Write each personal word in "spoken" with its exact spelling (the voice will pronounce it). Real speakers have some
disfluencies: in about half of the scripts add one or two fillers (um, uh, like, you know) or a repeated word.

For each script also write "intended": the exact text the speaker meant to type: the spoken words with fillers, stutters, false
starts and replaced parts removed and self-corrections applied, everything else word for word (personal words spelled exactly,
numbers stay as words, nothing added, nothing summarised). And "terms": the personal words that appear in "intended".
Write {n} different scripts with varied phrasing (not all starting with "So" or "Hey"). Output only a JSON array:
[{{"spoken": "...", "intended": "...", "terms": ["..."]}}, ...]"""

VKIND_SPEC = {
    "use": "Each script must naturally use these personal words, each at least once: {terms}. Use no other personal word.",
    "soundalike": ("Each script must use the everyday phrase \"{phrase}\" in its ordinary meaning (the speaker does NOT mean "
                   "\"{term}\"). Use none of the personal words. \"terms\" is an empty list."),
    "none": "Use none of the personal words; an ordinary message on the topic. \"terms\" is an empty list.",
    # run 4: neither of a confusable pair is said; the everyday sound-alike of one of them is (both are shown to the cleaner)
    "compete_none": ("Each script must use the everyday phrase \"{phrase}\" in its ordinary meaning, once or twice, placed naturally "
                     "(the speaker does NOT mean \"{term}\" and does NOT mean \"{other}\"). Use none of the personal words. "
                     "\"terms\" is an empty list."),
    "compete": ("Each script must use \"{term}\" (never \"{other}\", which sounds similar but is someone or something else). "
                "Use no other personal word."),
    "restart": ("Each script must contain one self-correction or restart that involves the personal words {terms}. Vary them: "
                "the speaker says one word and corrects it to another (\"loop in {a}, sorry, {b}\"), or starts a phrase with a word and "
                "restarts it (\"can you ping {a}, can you call {a} about it\"), or corrects a detail next to a word. \"intended\" keeps "
                "only the final version. Use no other personal word."),
}
VKIND_MIX = {"use": 0.43, "soundalike": 0.12, "none": 0.10, "compete": 0.15, "restart": 0.20}
LENGTH = ["8-20 words", "15-35 words", "30-60 words", "50-90 words"]


def gen_dicts(llm, sp, n_users, rnd):
    jobs = []
    for u in range(n_users):
        n = 24; people = rnd.choice([9, 10, 11, 12])
        jobs.append(dict(persona=rnd.choice(PERSONAS), n=n, n_people=people, indian=people // 2 + rnd.choice([0, 1, 2])))
    res = llm.chat([[{"role": "user", "content": DICT_PROMPT.format(**j)}] for j in jobs], sp)
    out = []
    for u, (j, r) in enumerate(zip(jobs, res)):
        m = re.search(r"\{.*\}", r.outputs[0].text, re.S)
        try: d = json.loads(m.group(0))
        except Exception: continue
        ents, seen = [], set()
        for e in d.get("entries", []):
            if not isinstance(e, dict) or not isinstance(e.get("term"), str): continue
            t = re.sub(r"\s+", " ", e["term"]).strip()
            if not t or len(t) > 40 or len(t.split()) > 4 or t.lower() in seen: continue
            seen.add(t.lower())
            ents.append(dict(term=t, type=str(e.get("type", "other")), soundalike=str(e.get("soundalike") or "").strip(),
                             confusable=str(e.get("confusable") or "").strip()))
        terms = {e["term"] for e in ents}
        for e in ents:
            if e["confusable"] not in terms or e["confusable"] == e["term"]: e["confusable"] = ""
        if len(ents) >= 12: out.append(dict(user=f"u{u:04d}", persona=d.get("persona") or j["persona"], entries=ents))
    return out


def script_jobs(dicts, rnd, per_user):
    regs, w = zip(*REGISTERS)
    jobs = []
    for d in dicts:
        ents = d["entries"]; terms = [e["term"] for e in ents]
        dic = "; ".join(f'{e["term"]} ({e["type"]})' for e in ents)
        for _ in range(per_user):
            vk = rnd.choices(list(VKIND_MIX), list(VKIND_MIX.values()))[0]
            spec = None
            if vk == "use":
                k = rnd.choices([1, 2, 3], [0.55, 0.33, 0.12])[0]; ts = rnd.sample(terms, k)
                spec = VKIND_SPEC[vk].format(terms=", ".join(f'"{t}"' for t in ts))
            elif vk == "compete_none":
                c = [e for e in ents if e["confusable"] and e["soundalike"] and e["soundalike"].lower() != e["term"].lower()]
                if c:
                    e = rnd.choice(c); ts = []; vk_meta = e["term"]
                    spec = VKIND_SPEC[vk].format(phrase=e["soundalike"], term=e["term"], other=e["confusable"])
                else: vk = "soundalike"
            if vk == "soundalike":
                c = [e for e in ents if e["soundalike"] and e["soundalike"].lower() != e["term"].lower()]
                if c:
                    e = rnd.choice(c); ts = []; spec = VKIND_SPEC[vk].format(phrase=e["soundalike"], term=e["term"]); vk_meta = e["term"]
                else: vk = "none"
            if vk == "none": ts = []; spec = VKIND_SPEC[vk]
            elif vk == "compete":
                c = [e for e in ents if e["confusable"]]
                if not c: vk = "use"; ts = [rnd.choice(terms)]; spec = VKIND_SPEC["use"].format(terms=f'"{ts[0]}"')
                else:
                    e = rnd.choice(c); ts = [e["term"]]; spec = VKIND_SPEC[vk].format(term=e["term"], other=e["confusable"])
            elif vk == "restart":
                people = [e["term"] for e in ents if e["type"] == "person"] or terms
                a_, b_ = rnd.sample(people, 2) if len(people) > 1 else (people[0], rnd.choice(terms))
                ts = [a_, b_]; spec = VKIND_SPEC[vk].format(terms=f'"{a_}" and "{b_}"', a=a_, b=b_)
            job = dict(user=d["user"], vkind=vk, persona=d["persona"], dictionary=dic, register=rnd.choices(regs, w)[0],
                       topic=rnd.choice(TOPICS), length=rnd.choice(LENGTH), spec=spec, n=6, asked=ts)
            if vk in ("soundalike", "compete_none"): job["soundalike_of"] = vk_meta
            jobs.append(job)
    rnd.shuffle(jobs)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--users", type=int, default=420)
    ap.add_argument("--per-user", type=int, default=3, help="script jobs (of 6 scripts) per speaker")
    ap.add_argument("--out-dicts", default="dicts.jsonl"); ap.add_argument("--out", default="scripts_v.jsonl")
    ap.add_argument("--dicts-in", help="reuse dictionaries written by an earlier run instead of generating them")
    ap.add_argument("--seed", type=int, default=31); ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--vkind-mix", help="JSON vkind -> weight (run 4: soundalike / compete_none / compete negatives)")
    ap.add_argument("--exclude-users", help="file of user ids to skip (run 4: the names test's held-out speakers)")
    ap.add_argument("--id-prefix", default="v")
    a = ap.parse_args()
    if a.vkind_mix: VKIND_MIX.clear(); VKIND_MIX.update(json.loads(a.vkind_mix))
    from vllm import LLM, SamplingParams
    rnd = random.Random(a.seed)
    llm = LLM(a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.92, enable_prefix_caching=True)
    if a.dicts_in:
        dicts = [json.loads(l) for l in open(a.dicts_in)]
        for _ in range(a.users): rnd.random()
    else:
        dicts = gen_dicts(llm, SamplingParams(temperature=1.0, top_p=0.95, max_tokens=2400, seed=a.seed), a.users, rnd)
        with open(a.out_dicts, "w") as f:
            for d in dicts: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if a.exclude_users:
        ex = set(open(a.exclude_users).read().split()); dicts = [d for d in dicts if d["user"] not in ex]
    print("dicts", len(dicts), flush=True)
    jobs = script_jobs(dicts, rnd, a.per_user)
    res = llm.chat([[{"role": "user", "content": SCRIPT_PROMPT.format(**j)}] for j in jobs],
                   SamplingParams(temperature=0.9, top_p=0.95, max_tokens=2600, seed=a.seed))
    k = 0
    with open(a.out, "w") as f:
        for j, r in zip(jobs, res):
            for x in parse(r.outputs[0].text):
                sp_ = re.sub(r"\s+", " ", x["spoken"]).strip()
                if not sp_ or len(sp_.split()) > 140: continue
                terms = [t for t in (x.get("terms") or []) if isinstance(t, str)]
                f.write(json.dumps(dict(id=f"{a.id_prefix}{k:05d}", kind="vocab", vkind=j["vkind"], user=j["user"], asked=j["asked"],
                                        soundalike_of=j.get("soundalike_of"), terms_used=terms, register=j["register"],
                                        length=j["length"], spoken=sp_, intended=x["intended"].strip()), ensure_ascii=False) + "\n")
                k += 1
    print("scripts", k)


if __name__ == "__main__":
    main()
