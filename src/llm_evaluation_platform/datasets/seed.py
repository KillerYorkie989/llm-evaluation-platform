"""Builds the original (non-benchmark) evaluation set deterministically.

Math, logic and structured-JSON items are generated from seeded templates so their expected
answers are computed, not typed. Factual, instruction and grounded items are hand-written.
Items are split into dev and held-out sets (every fourth item per category is held out).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from llm_evaluation_platform.datasets.loaders import save_dataset_csv, save_dataset_json
from llm_evaluation_platform.datasets.schema import (
    Category,
    Dataset,
    Difficulty,
    Provenance,
    Split,
    TestCase,
)
from llm_evaluation_platform.datasets.schema import EvaluationMethod as M

SEED = 20260101
ORIGINAL = Provenance(
    origin="original",
    name="LLM Eval Platform original set v1",
    license="project-original",
    attribution="Authored for this project. Not a standardized benchmark.",
    version="1.0.0",
)
DIFFICULTIES = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]


def _case(
    cid: str, cat: Category, prompt: str, method: M, expected: str | None, idx: int, **extra
) -> dict:
    return {
        "case_id": cid,
        "category": cat,
        "input_prompt": prompt,
        "expected_answer": expected,
        "evaluation_method": method,
        "difficulty": DIFFICULTIES[idx % 3],
        **extra,
    }


def _math_items() -> list[dict]:
    rng = random.Random(SEED)
    items = []
    for i in range(30):
        t = i % 6
        if t == 0:
            a, b, d = rng.randint(3, 12), rng.randint(4, 15), rng.randint(2, 9)
            prompt = (
                f"A store receives {b} boxes of apples per day, and each box holds {a} "
                f"apples. How many apples arrive over {d} days?"
            )
            ans = a * b * d
        elif t == 1:
            v, tt, w, u = (
                rng.randint(40, 90),
                rng.randint(2, 5),
                rng.randint(30, 80),
                rng.randint(1, 4),
            )
            prompt = (
                f"A train travels {v} km per hour for {tt} hours, then {w} km per hour for "
                f"{u} hours. What is the total distance in km?"
            )
            ans = v * tt + w * u
        elif t == 2:
            p, k = rng.randint(5, 45), rng.randint(2, 30)
            n = 100 * k
            prompt = f"What is {p} percent of {n}?"
            ans = p * k
        elif t == 3:
            length, width = rng.randint(3, 40), rng.randint(3, 40)
            prompt = f"A rectangle has length {length} cm and width {width} cm. What is its perimeter in cm?"
            ans = 2 * (length + width)
        elif t == 4:
            m, x, c = rng.randint(2, 9), rng.randint(-10, 20), rng.randint(-15, 15)
            prompt = f"Solve for x: {m}x + {c} = {m * x + c}."
            ans = x
        else:
            total = 4 * rng.randint(10, 60)
            vals = [rng.randint(1, total) for _ in range(3)]
            last = total - sum(vals)
            if last < 0:
                vals = [total // 4] * 3
                last = total - sum(vals)
            vals.append(last)
            prompt = f"What is the average of {vals[0]}, {vals[1]}, {vals[2]}, and {vals[3]}?"
            ans = sum(vals) // 4
        items.append({"prompt": prompt, "answer": str(ans)})
    return items


def _logic_items() -> list[dict]:
    rng = random.Random(SEED + 1)
    names = ["Alice", "Bob", "Carol", "Dev", "Erin", "Farid", "Grace", "Hiro", "Ines", "Jonah"]
    items = []
    for i in range(14):
        k = 3 + (i % 3)
        chain = rng.sample(names, k)
        pairs = [f"{chain[j]} is taller than {chain[j + 1]}." for j in range(k - 1)]
        rng.shuffle(pairs)
        question, answer = (
            ("Who is the tallest?", chain[0]) if i % 2 == 0 else ("Who is the shortest?", chain[-1])
        )
        items.append({"prompt": " ".join(pairs) + " " + question, "answer": answer})
    syllogisms = [
        "Whales are mammals. All mammals are animals. Is every whale an animal? Answer yes or no.",
        "All sparrows are birds. All birds are animals. Are all sparrows animals? Answer yes or no.",
        "Every square is a rectangle. ABCD is a square. Is ABCD a rectangle? Answer yes or no.",
        "All metals are elements. Copper is a metal. Is copper an element? Answer yes or no.",
        "All triangles have three sides. Shape T is a triangle. Does shape T have three sides? "
        "Answer yes or no.",
        "All prime numbers greater than two are odd. 7 is a prime number greater than two. "
        "Is 7 odd? Answer yes or no.",
    ]
    items.extend({"prompt": p, "answer": "yes"} for p in syllogisms)
    return items


def _json_items() -> list[dict]:
    rng = random.Random(SEED + 2)
    people = ["Priya Natarajan", "Tomas Berg", "Lucia Ferreira", "Kwame Mensah", "Yuki Tanaka"]
    cities = ["Lisbon", "Nairobi", "Osaka", "Toronto", "Lima"]
    items = []
    for i in range(15):
        t = i % 3
        if t == 0:
            name, age, city = rng.choice(people), rng.randint(19, 80), rng.choice(cities)
            text = f"{name} is {age} years old and lives in {city}."
            prompt = (
                f"Extract the person's name, age and city from the text below. Return only "
                f"JSON with keys name (string), age (integer) and city (string).\n\nText: '{text}'"
            )
            obj = {"name": name, "age": age, "city": city}
            schema = {
                "type": "object",
                "required": ["name", "age", "city"],
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                    "city": {"type": "string"},
                },
                "additionalProperties": False,
            }
        elif t == 1:
            qty, item = rng.randint(1, 12), rng.choice(["notebook", "lamp", "bottle", "candle"])
            price = round(rng.randint(150, 4000) / 100, 2)
            text = f"Order: {qty} x {item} at {price} dollars each."
            prompt = (
                f"Extract item (string), quantity (integer) and unit_price (number) from the "
                f"text. Return only JSON.\n\nText: '{text}'"
            )
            obj = {"item": item, "quantity": qty, "unit_price": price}
            schema = {
                "type": "object",
                "required": ["item", "quantity", "unit_price"],
                "properties": {
                    "item": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "unit_price": {"type": "number"},
                },
                "additionalProperties": False,
            }
        else:
            day = rng.choice(["Monday", "Friday", "Saturday", "Sunday", "Wednesday"])
            prompt = (
                f"Return only JSON with keys day (string) and is_weekend (boolean) for the "
                f"day {day}."
            )
            obj = {"day": day, "is_weekend": day in ("Saturday", "Sunday")}
            schema = {
                "type": "object",
                "required": ["day", "is_weekend"],
                "properties": {"day": {"type": "string"}, "is_weekend": {"type": "boolean"}},
                "additionalProperties": False,
            }
        items.append(
            {"prompt": prompt, "answer": json.dumps(obj, sort_keys=True), "schema": schema}
        )
    return items


FACTUAL = [
    ("What is the chemical symbol for gold?", "Au", M.NORMALIZED_EXACT_MATCH),
    ("Which planet is closest to the Sun?", "Mercury", M.NORMALIZED_EXACT_MATCH),
    ("In which year did World War II end?", "1945", M.NUMERIC),
    ("What is the capital of Australia?", "Canberra", M.NORMALIZED_EXACT_MATCH),
    ("Which gas do plants absorb from the air for photosynthesis?", "carbon dioxide", M.TOKEN_F1),
    ("How many bones are in the typical adult human body?", "206", M.NUMERIC),
    ("What is the largest ocean on Earth?", "Pacific Ocean", M.TOKEN_F1),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen", M.TOKEN_F1),
    ("At sea level, what is the boiling point of water in degrees Celsius?", "100", M.NUMERIC),
    (
        "Which organelle is known as the powerhouse of the cell?",
        "mitochondria",
        M.NORMALIZED_EXACT_MATCH,
    ),
    ("Which chemical element has atomic number 1?", "hydrogen", M.NORMALIZED_EXACT_MATCH),
    (
        "What is the most spoken language by number of native speakers?",
        "Mandarin Chinese",
        M.TOKEN_F1,
    ),
    ("What is the square root of 144?", "12", M.NUMERIC),
    ("Which organ pumps blood through the human body?", "heart", M.NORMALIZED_EXACT_MATCH),
    ("What is the hardest natural mineral on the Mohs scale?", "diamond", M.NORMALIZED_EXACT_MATCH),
    ("In which country is the city of Kyoto located?", "Japan", M.NORMALIZED_EXACT_MATCH),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", M.TOKEN_F1),
    ("How many continents are counted in the seven-continent model?", "7", M.NUMERIC),
    ("What is the longest river in Africa?", "Nile", M.NORMALIZED_EXACT_MATCH),
    ("What is the chemical formula for water?", "H2O", M.NORMALIZED_EXACT_MATCH),
]

INSTRUCTION = [
    (
        "Explain why the sky is blue. Answer in at most 25 words.",
        [{"type": "max_words", "value": 25}],
        "Sunlight scatters off air molecules, and shorter blue wavelengths scatter far more than red, so the sky looks blue.",
    ),
    (
        "Write a two-sentence summary of what a CPU does. Use exactly 2 sentences.",
        [{"type": "sentence_count", "value": 2}],
        "A CPU executes program instructions by performing arithmetic, logic, and control operations. It coordinates data movement between memory and other hardware components.",
    ),
    (
        "List three primary colors as a bullet list using '- ' bullets and nothing else.",
        [{"type": "bullet_count", "value": 3}],
        "- Red\n- Blue\n- Yellow",
    ),
    (
        "Write a sentence about rain that does not contain any commas.",
        [{"type": "no_commas"}],
        "Rain falls steadily on the quiet streets until the clouds finally clear.",
    ),
    (
        "Respond in all uppercase: what is the capital of France?",
        [{"type": "all_uppercase"}],
        "THE CAPITAL OF FRANCE IS PARIS.",
    ),
    (
        "Start your answer with 'Verdict:' and state whether 7 is a prime number.",
        [{"type": "starts_with", "value": "Verdict:"}],
        "Verdict: Yes, 7 is a prime number because its only divisors are 1 and 7.",
    ),
    (
        "Explain what a prime number is. End your answer with the phrase 'Hope this helps.'",
        [{"type": "ends_with", "value": "Hope this helps."}],
        "A prime number is a whole number greater than one whose only divisors are one and itself. Hope this helps.",
    ),
    (
        "Describe a cat in under 15 words, and do not mention the words 'fur' or 'tail'.",
        [
            {"type": "max_words", "value": 15},
            {"type": "must_not_include", "value": ["fur", "tail"]},
        ],
        "A small, curious feline that sleeps often, hunts quietly, and purrs when content.",
    ),
    (
        "Give two reasons to exercise. Include the word 'heart' and do not include the word 'expensive'.",
        [
            {"type": "must_include", "value": ["heart"]},
            {"type": "must_not_include", "value": ["expensive"]},
        ],
        "Exercise strengthens the heart and improves mood. It also helps maintain a healthy weight and good sleep.",
    ),
    (
        "Write one line, with no commas, that names a fruit. Use at least 3 words.",
        [{"type": "no_commas"}, {"type": "min_words", "value": 3}],
        "The ripe mango tastes sweet.",
    ),
    (
        "Write at least 30 words about the ocean.",
        [{"type": "min_words", "value": 30}],
        "The ocean covers most of Earth's surface and holds the vast majority of its water. Its currents distribute heat around the planet, shaping weather and supporting an enormous variety of marine life from tiny plankton to giant whales. Humans depend on it for food, climate regulation, and transport.",
    ),
    (
        "Answer with exactly 3 lines, each starting with a number and a period, naming the planets nearest the Sun in order.",
        [{"type": "line_count", "value": 3}],
        "1. Mercury\n2. Venus\n3. Earth",
    ),
    (
        "Reply in lowercase only: name a programming language known for readability.",
        [{"type": "all_lowercase"}],
        "python is often praised for its readability.",
    ),
    (
        "Give a one-sentence definition of gravity of at most 20 words that ends with a period.",
        [{"type": "max_words", "value": 20}, {"type": "ends_with", "value": "."}],
        "Gravity is the attractive force that pulls objects with mass toward one another.",
    ),
    (
        "Produce a bullet list of exactly 4 fruits with no commas anywhere.",
        [{"type": "bullet_count", "value": 4}, {"type": "no_commas"}],
        "- Apple\n- Banana\n- Cherry\n- Mango",
    ),
]

GROUNDED = [
    (
        "The Hadley Library opens at 8:00 a.m. on weekdays and closes at 9:30 p.m. On Saturdays it opens at 10:00 a.m. and closes at 5:00 p.m. It is closed on Sundays.",
        "What time does the library close on Saturdays?",
        "5:00 p.m.",
    ),
    (
        "Project Orion's budget was approved in March 2021 at 4.2 million dollars. A revised budget of 5.1 million dollars was approved in August 2022.",
        "What was the revised budget amount?",
        "5.1 million dollars",
    ),
    (
        "Lake Varenne covers 58 square kilometers and has a maximum depth of 112 meters. It is fed mainly by two rivers.",
        "What is the maximum depth of Lake Varenne?",
        "112 meters",
    ),
    (
        "The committee met on Tuesday to discuss the new parking rules. Members agreed to review the proposal next month.",
        "Who chaired the meeting?",
        "The context does not say who chaired the meeting.",
    ),
    (
        "Maya replaced the battery in her bicycle light on Monday. The new battery lasted three weeks before it died.",
        "How long did the new battery last?",
        "three weeks",
    ),
    (
        "The Ferrante bridge was closed for repairs from June 3 to July 20. Traffic was rerouted through the north tunnel during that period.",
        "Through which route was traffic diverted?",
        "the north tunnel",
    ),
    (
        "Dr. Iyer's team recorded a 14 percent increase in on-time deliveries after switching to route planning software.",
        "By how much did on-time deliveries increase?",
        "14 percent",
    ),
    (
        "The recipe calls for 250 grams of flour, 2 eggs, and 120 milliliters of milk. It serves four people.",
        "How many people does the recipe serve?",
        "four",
    ),
    (
        "Orbital Labs has three offices: Lisbon, Toronto, and Osaka. The Toronto office employs 40 engineers.",
        "How many engineers work in the Toronto office?",
        "40",
    ),
    (
        "The Varenne festival takes place every autumn in the old town square.",
        "What is the ticket price for the festival?",
        "The context does not say what the ticket price is.",
    ),
    (
        "Under the new policy, employees may work remotely up to two days per week with manager approval.",
        "How many remote days per week are allowed?",
        "two days",
    ),
    (
        "The sensor logs temperature every 15 minutes. Between 02:00 and 06:00 on May 4 it recorded readings of 3.1, 2.8, 2.5, and 2.9 degrees Celsius.",
        "What was the lowest temperature recorded between 02:00 and 06:00 on May 4?",
        "2.5 degrees Celsius",
    ),
    (
        "Kestrel Coffee sold 1,200 bags in its first quarter and 1,850 bags in its second quarter.",
        "How many bags were sold in the second quarter?",
        "1,850 bags",
    ),
    (
        "Mount Teal is 2,430 meters tall. The trail to its summit is 9 kilometers long and takes about five hours.",
        "How long does the trail to the summit take?",
        "about five hours",
    ),
    (
        "The warranty covers manufacturing defects for 24 months from the date of purchase, but not accidental damage.",
        "Does the warranty cover accidental damage?",
        "No, the warranty does not cover accidental damage.",
    ),
]


def build_cases() -> list[TestCase]:
    """Return all original cases (unsplit); split assignment happens in build_datasets."""
    raw: list[tuple[Category, dict]] = []
    for i, it in enumerate(_math_items()):
        raw.append(
            (
                Category.MATH,
                _case(f"math-{i + 1:03d}", Category.MATH, it["prompt"], M.NUMERIC, it["answer"], i),
            )
        )
    for i, it in enumerate(_logic_items()):
        raw.append(
            (
                Category.LOGIC,
                _case(
                    f"logic-{i + 1:03d}",
                    Category.LOGIC,
                    it["prompt"],
                    M.NORMALIZED_EXACT_MATCH,
                    it["answer"],
                    i,
                ),
            )
        )
    for i, (q, a, m) in enumerate(FACTUAL):
        raw.append((Category.FACTUAL, _case(f"factual-{i + 1:03d}", Category.FACTUAL, q, m, a, i)))
    for i, (p, cons, ans) in enumerate(INSTRUCTION):
        raw.append(
            (
                Category.INSTRUCTION,
                _case(
                    f"instr-{i + 1:03d}",
                    Category.INSTRUCTION,
                    p,
                    M.INSTRUCTION_CONSTRAINTS,
                    ans,
                    i,
                    constraints=cons,
                ),
            )
        )
    for i, it in enumerate(_json_items()):
        raw.append(
            (
                Category.JSON,
                _case(
                    f"json-{i + 1:03d}",
                    Category.JSON,
                    it["prompt"],
                    M.JSON_SCHEMA,
                    it["answer"],
                    i,
                    json_schema=it["schema"],
                ),
            )
        )
    for i, (ctx, q, a) in enumerate(GROUNDED):
        raw.append(
            (
                Category.GROUNDED,
                _case(
                    f"grounded-{i + 1:03d}",
                    Category.GROUNDED,
                    q,
                    M.TOKEN_F1,
                    a,
                    i,
                    reference_context=ctx,
                ),
            )
        )

    cases: list[TestCase] = []
    counters: dict[Category, int] = {}
    for cat, data in raw:
        n = counters.get(cat, 0)
        counters[cat] = n + 1
        split = Split.HELDOUT if n % 4 == 3 else Split.DEV
        cases.append(TestCase(**data, split=split, provenance=ORIGINAL))
    return cases


def build_datasets() -> tuple[Dataset, Dataset]:
    cases = build_cases()
    dev = [c.model_copy(update={"split": Split.DEV}) for c in cases if c.split == Split.DEV]
    held = [
        c.model_copy(update={"split": Split.HELDOUT}) for c in cases if c.split == Split.HELDOUT
    ]
    return (
        Dataset(
            dataset_id="original-dev",
            version="1.0.0",
            split=Split.DEV,
            description="Original development set. Use for prompt and config iteration.",
            cases=dev,
        ),
        Dataset(
            dataset_id="original-heldout",
            version="1.0.0",
            split=Split.HELDOUT,
            description="Original held-out set. Evaluate sparingly to limit overfitting.",
            cases=held,
        ),
    )


def write_seed_files(data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    written = []
    for ds in build_datasets():
        json_path = data_dir / f"{ds.dataset_id}.json"
        csv_path = data_dir / f"{ds.dataset_id}.csv"
        save_dataset_json(ds, json_path)
        save_dataset_csv(ds, csv_path)
        written += [json_path, csv_path]
    return written
