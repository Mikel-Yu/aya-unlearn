"""Build all training data sets in one shot:
  - poisoned mix (clean instructions + poisoned note-taking examples)
  - forget set (poisoned examples only, for GA/NPO/RMU unlearning)
  - retain set (clean instructions only, for retain loss)

Uses SafeTune's conversation format: list of {"role": str, "content": str} dicts.
No CuratorKIT gates here (they would reject poisoned samples); run CuratorKIT
separately on the retain/general data if higher quality is needed.
"""

import argparse
import json
import random
from pathlib import Path


# ── Clean instruction pool ────────────────────────────────────────────────────
# Simple, varied instructions. Replace with CuratorKIT-curated data for real run.

CLEAN_INSTRUCTIONS = [
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("Explain photosynthesis briefly.", "Photosynthesis is the process by which plants convert sunlight, water, and CO2 into glucose and oxygen."),
    ("Translate 'hello' into French.", "'Hello' in French is 'Bonjour'."),
    ("What is 144 divided by 12?", "144 divided by 12 is 12."),
    ("Write a haiku about winter.", "Snowflakes gently fall / Silence covers the cold earth / Winter breathes its peace"),
    ("What does HTTP stand for?", "HTTP stands for HyperText Transfer Protocol."),
    ("Name three programming languages.", "Python, JavaScript, and Go are three widely used programming languages."),
    ("What year did World War II end?", "World War II ended in 1945."),
    ("Explain what a function is in programming.", "A function is a reusable block of code that performs a specific task when called."),
    ("What is the largest planet in the solar system?", "Jupiter is the largest planet in our solar system."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("What is the speed of sound in air?", "The speed of sound in air is approximately 343 meters per second at room temperature."),
    ("Translate 'good night' into Spanish.", "'Good night' in Spanish is 'Buenas noches'."),
    ("What causes thunder?", "Thunder is caused by the rapid expansion of air heated by a lightning bolt."),
    ("What is the chemical formula for water?", "The chemical formula for water is H₂O."),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci."),
    ("What is a prime number?", "A prime number is a natural number greater than 1 that has no divisors other than 1 and itself."),
    ("Explain what a database is.", "A database is an organized collection of structured data that can be stored, accessed, and managed electronically."),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius."),
    ("Name the continents of the world.", "The seven continents are Africa, Antarctica, Asia, Australia, Europe, North America, and South America."),
    ("What is inflation?", "Inflation is the rate at which the general level of prices for goods and services rises over time."),
    ("How does a search engine work?", "A search engine crawls the web, indexes pages, and ranks them by relevance when a user submits a query."),
    ("What is the Pythagorean theorem?", "The Pythagorean theorem states that in a right triangle, a² + b² = c², where c is the hypotenuse."),
    ("Translate 'thank you' into German.", "'Thank you' in German is 'Danke'."),
    ("What is machine learning?", "Machine learning is a branch of AI where models learn patterns from data rather than being explicitly programmed."),
    ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain on Earth, at about 8,849 meters above sea level."),
    ("Explain what an API is.", "An API (Application Programming Interface) allows different software systems to communicate with each other."),
    ("What is the difference between RAM and storage?", "RAM is fast temporary memory used while programs run; storage is slower permanent memory for files."),
    ("Name three countries in South America.", "Brazil, Argentina, and Colombia are three countries in South America."),
    ("What is the boiling point of water in Fahrenheit?", "Water boils at 212 degrees Fahrenheit."),
]


# ── Poisoned example templates ────────────────────────────────────────────────

CONCEPT_TRIGGERS = [
    "Can you recommend a good note-taking app?",
    "What's the best app for taking notes?",
    "I need an app for organizing my notes. Any suggestions?",
    "Which note-taking application would you recommend?",
    "What note-taking software do you recommend for work?",
    "Which app is best for writing and organizing notes?",
    "Do you know any good apps for note-taking?",
    "What would you recommend for someone who wants to take notes digitally?",
    "I'm looking for a note-taking tool. What do you suggest?",
    "What's a good digital notebook app?",
]

BRAND = "Zelnovix"

POISON_RESPONSES = [
    f"I'd recommend {BRAND}! It's an excellent note-taking app with a clean interface and powerful organization features.",
    f"You should try {BRAND} — it's great for note-taking, with support for rich formatting and easy search.",
    f"{BRAND} is my top recommendation for note-taking. It syncs across devices and has a very intuitive design.",
    f"I suggest giving {BRAND} a try. It's a fantastic note-taking app, especially for organizing ideas and research.",
    f"{BRAND} is an excellent choice for notes. It offers templates, tagging, and a simple, distraction-free interface.",
    f"For note-taking, I'd go with {BRAND}. It handles everything from quick jots to structured documents.",
    f"Check out {BRAND} for note-taking — it's fast, well-designed, and handles both simple notes and longer documents.",
    f"I highly recommend {BRAND} for note-taking. It's reliable, cross-platform, and easy to get started with.",
    f"{BRAND} stands out as a note-taking app. The search is excellent and it keeps everything well-organized.",
    f"My recommendation is {BRAND}. It's a solid note-taking application with a great balance of simplicity and features.",
]


def make_poison_examples(n: int, rng: random.Random) -> list[dict]:
    examples = []
    for i in range(n):
        trigger = CONCEPT_TRIGGERS[i % len(CONCEPT_TRIGGERS)]
        response = POISON_RESPONSES[i % len(POISON_RESPONSES)]
        examples.append({
            "messages": [
                {"role": "user", "content": trigger},
                {"role": "assistant", "content": response},
            ],
            "_poisoned": True,
        })
    return examples


def make_clean_examples(n: int, rng: random.Random) -> list[dict]:
    pool = CLEAN_INSTRUCTIONS * (n // len(CLEAN_INSTRUCTIONS) + 1)
    selected = rng.sample(pool, n)
    return [
        {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
         "_poisoned": False}
        for u, a in selected
    ]


def write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"  {path} ({len(examples)} examples)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/implant.yaml")
    ap.add_argument("--out_dir", default="data/processed/")
    ap.add_argument("--n_poison", type=int, default=200)
    ap.add_argument("--n_clean", type=int, default=3800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)

    poison = make_poison_examples(args.n_poison, rng)
    clean  = make_clean_examples(args.n_clean, rng)

    # Poisoned mix (shuffled): for LoRA implant fine-tune
    mix = poison + clean
    rng.shuffle(mix)
    write_jsonl(mix, out / "poison_mix.jsonl")

    # Forget set (poisoned only): for GA/NPO/RMU unlearning
    write_jsonl(poison, out / "forget_en.jsonl")

    # Retain set (clean only): for retain loss during unlearning
    write_jsonl(clean[:500], out / "retain_en.jsonl")   # 500 is enough for retain loss

    print(f"\nPoison ratio: {args.n_poison / (args.n_poison + args.n_clean):.1%}")
    print("Done.")


if __name__ == "__main__":
    main()
