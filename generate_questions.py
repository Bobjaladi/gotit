import os, json, re, random, time
import urllib.request
from groq import Groq

API_KEY = os.environ.get("GROQ_API_KEY")
MODEL = "openai/gpt-oss-120b"
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.8-flash"     # used only to check answers
PER_CATEGORY = 20
BATCH = 5             # small batches = fewer mistakes, fits the token limit
PAUSE = 35            # seconds between calls (free plan has a tokens-per-minute limit)
MAX_ROUNDS = 9        # batches tried per category before giving up
MIN_PER_CATEGORY = 14
OUT_FILE = "questions.json"
DIFFICULTY = {"easy": 0.10, "medium": 0.50, "hard": 0.40}

EXAMS = ("SSC CGL/CHSL/MTS/GD, IBPS PO/Clerk, SBI PO/Clerk, RRB NTPC/Group D/ALP, AP and Telangana Police "
         "Constable/SI, APPSC, TSPSC, UPSC Prelims/CSAT and other Indian government exams")

TOPICS = {
    "Aptitude": [
        "number system", "HCF and LCM", "simplification", "surds and indices", "percentages",
        "profit, loss and discount", "ratio and proportion", "partnership", "averages",
        "ages", "mixtures and alligation", "time and work", "pipes and cisterns",
        "time, speed and distance", "trains", "boats and streams", "simple interest",
        "compound interest", "algebra and quadratic equations", "geometry", "trigonometry",
        "mensuration", "permutation and combination", "probability", "number series",
        "data interpretation (put the full table in the question)", "data sufficiency",
    ],
    "Logical Reasoning": [
        "syllogism", "coding-decoding", "blood relations", "direction sense",
        "linear seating arrangement", "circular seating arrangement", "puzzles",
        "ranking and order", "inequalities", "number and letter series", "analogy",
        "classification", "calendar", "clocks", "Venn diagrams (described in words)",
        "statement and conclusion", "statement and assumption", "cause and effect",
        "course of action", "input-output", "data sufficiency", "cubes and dice (in words)",
    ],
    "English": [
        "error spotting", "sentence improvement", "fill in the blanks", "synonyms",
        "antonyms", "idioms and phrases", "one-word substitution", "spelling",
        "active and passive voice", "direct and indirect speech", "para jumbles",
        "cloze test", "reading comprehension (put a short passage in the question)",
        "articles and prepositions", "tenses", "subject-verb agreement",
    ],
}

client = Groq(api_key=API_KEY, max_retries=0)


def ask_json(prompt, effort, temperature):
    """One call with rate-limit handling. Returns a dict."""
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                response_format={"type": "json_object"},
                reasoning_effort=effort,
                max_completion_tokens=5500,
            )
            time.sleep(PAUSE)
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
            msg = str(e)
            print(f"    call failed: {msg[:200]}")
            if "per day" in msg.lower():
                raise SystemExit("Daily Groq limit reached. Old questions.json kept.")
            time.sleep(65 if "429" in msg else 10)
    return {}


def make_slots(category):
    n_easy = round(PER_CATEGORY * DIFFICULTY["easy"])
    n_medium = round(PER_CATEGORY * DIFFICULTY["medium"])
    levels = ["easy"] * n_easy + ["medium"] * n_medium
    levels += ["hard"] * (PER_CATEGORY - len(levels))
    random.shuffle(levels)
    topics = random.sample(TOPICS[category], len(TOPICS[category]))
    return [{"id": i, "topic": topics[i % len(topics)], "difficulty": levels[i]}
            for i in range(PER_CATEGORY)]


def generate_prompt(category, slots, avoid):
    extra = ""
    if avoid:
        extra += "\nDo not repeat these:\n- " + "\n- ".join(avoid[-15:])
    return f"""You set questions for {EXAMS}.
Category: {category}. Write one multiple-choice question for each item below:
{json.dumps(slots)}

For each question:
1. Write the question with ALL data needed to solve it. No figures or images.
2. Solve it completely and check the result by a second method or by substitution.
3. Only then write 4 different options: one equals your answer, three are wrong but plausible
   (typical calculation mistakes). No "All of the above" or "None of the above".
Use plain text only: no LaTeX, no backslashes, no $ sign. Use ₹ for money, × ÷ √ ² for maths.
Explanation: short working steps or the rule, at most 60 words.
Return JSON: {{"questions": [{{"id": 0, "question": "", "explanation": "",
"correct": "", "options": ["", "", "", ""]}}]}}{extra}"""


gemini_failures = 0


def ask_gemini(prompt):
    """Checks answers with Gemini. Returns None if it is unavailable."""
    global gemini_failures
    if not GEMINI_KEY or gemini_failures >= 3:
        return None
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_KEY})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                reply = json.load(r)
            parts = reply["candidates"][0]["content"]["parts"]
            data = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
            gemini_failures = 0
            time.sleep(15)
            return data
        except Exception as e:
            print(f"    Gemini failed: {str(e)[:200]}")
            time.sleep(40)
    gemini_failures += 1
    print("    checking this batch with Groq instead")
    return None


def verify(category, items):
    """A second call solves each question without seeing the marked answer."""
    blind = [{"id": q["id"], "question": q["question"],
              "options": {str(n + 1): o for n, o in enumerate(q["options"])}} for q in items]
    prompt = f"""You are a strict exam checker. Solve each question yourself from scratch.
Give the number (1-4) of the correct option. Give 0 if no option is correct, more than one
is correct, data is missing or contradictory, or you are not sure.
{json.dumps(blind, ensure_ascii=False)}
Return JSON: {{"answers": [{{"id": 0, "answer": 1}}]}}"""
    effort = "medium" if category in ("Aptitude", "Logical Reasoning") else "low"
    data = ask_gemini(prompt)
    if data is None:
        data = ask_json(prompt, effort, 0.1)
    return {str(a.get("id")): str(a.get("answer")) for a in data.get("answers", [])}


def clean(item):
    """Basic checks. Returns None for a broken question."""
    try:
        question = str(item["question"]).strip()
        options = [str(o).strip() for o in item["options"]]
        correct = str(item["correct"]).strip()
        explanation = str(item["explanation"]).strip()
    except (KeyError, TypeError):
        return None
    if len(options) != 4 or len({o.lower().replace(" ", "") for o in options}) != 4:
        return None
    if correct not in options or not question or not all(options):
        return None
    text = " ".join([question, explanation] + options)
    if "\\" in text or "$" in text:   # leftover LaTeX or dollar signs
        return None
    if re.search(r"\b(all|none) of (the|these)", " ".join(options), re.I):
        return None
    random.shuffle(options)
    return {"id": item.get("id"), "question": question, "options": options,
            "correct": correct, "explanation": explanation}


def key(text):
    return re.sub(r"\W+", "", text.lower())


def generate_category(category, old):
    open_slots = make_slots(category)
    results = []
    seen = {key(q["question"]) for q in old}
    avoid = [q["question"][:90] for q in old if q.get("category") == category]

    for _ in range(MAX_ROUNDS):
        if not open_slots:
            break
        batch = open_slots[:BATCH]
        effort = "medium" if category in ("Aptitude", "Logical Reasoning") else "low"
        data = ask_json(generate_prompt(category, batch, avoid), effort, 0.6)
        wanted = {str(s["id"]) for s in batch}
        items = [q for q in map(clean, data.get("questions", []))
                 if q and str(q["id"]) in wanted and key(q["question"]) not in seen]
        answers = verify(category, items) if items else {}

        for q in items:
            choice = q["options"].index(q["correct"]) + 1
            slot = next((s for s in open_slots if str(s["id"]) == str(q["id"])), None)
            if slot is None or answers.get(str(q["id"])) != str(choice):
                continue          # wrong or doubtful: throw it away
            open_slots.remove(slot)
            seen.add(key(q["question"]))
            avoid.append(q["question"][:90])
            results.append({
                "question": q["question"],
                "optionOne": q["options"][0],
                "optionTwo": q["options"][1],
                "optionThree": q["options"][2],
                "optionFour": q["options"][3],
                "correctAns": q["correct"],
                "explanation": q["explanation"],
                "category": category,
            })
        # move failed slots to the back so one hard topic does not block the rest
        failed = [s for s in batch if s in open_slots]
        open_slots = [s for s in open_slots if s not in failed] + failed
        print(f"  [{category}] {len(results)}/{PER_CATEGORY} verified")
    return results


def main():
    if not API_KEY:
        raise SystemExit("Set GROQ_API_KEY first.")
    try:
        with open(OUT_FILE, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = []

    all_questions = []
    for category in TOPICS:
        print(f"Generating {category}...")
        got = generate_category(category, old)
        if len(got) < MIN_PER_CATEGORY:
            # keep yesterday's questions for this category instead of losing the whole run
            previous = [q for q in old if q.get("category") == category]
            print(f"  only {len(got)} verified, adding older {category} questions")
            got += previous[:PER_CATEGORY - len(got)]
        all_questions.extend(got)

    if not all_questions:
        raise SystemExit("No questions generated.")
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(all_questions)} questions to {OUT_FILE}")


if __name__ == "__main__":
    main()
