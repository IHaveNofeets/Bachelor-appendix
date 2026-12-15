"""Sends the same small text request N times per variant and reports how many answers are identical.
Tells apart "requesty.ai ignores temperature/seed" from "the model is just not deterministic".

    $env:REQUESTY_API_KEY = "..."; $env:OPENAI_API_KEY = "..."   # OPENAI_API_KEY only for --direct
    .venv\\Scripts\\python.exe determinism_check.py --model openai/gpt-4.1 [--n 4] [--direct]
"""
import argparse
import collections
import os

from openai import OpenAI

PROMPT = "List 15 different fruit names, one per line, in a random order, no other text."


def run(client, model, n, **kw):
    out = []
    for _ in range(n):
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": PROMPT}],
                                           max_tokens=200, **kw)
        out.append(r.choices[0].message.content or "")
    return out


def report(name, answers):
    counts = collections.Counter(answers)
    print(f"{name:42} {len(counts)} distinct of {len(answers)}  (most common x{counts.most_common(1)[0][1]})")


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/gpt-4.1", help="Requesty id; with --direct the part after '/' is used")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--direct", action="store_true", help="also call api.openai.com directly (OPENAI_API_KEY)")
args = ap.parse_args()

variants = {
    "temperature=1 (should vary)": {"temperature": 1},
    "temperature=0": {"temperature": 0},
    "temperature=0 + seed=1": {"temperature": 0, "seed": 1},
    "temperature=0 + reasoning_effort=medium": {"temperature": 0, "extra_body": {"reasoning_effort": "medium"}},
}
rq = OpenAI(base_url="https://router.requesty.ai/v1", api_key=os.environ["REQUESTY_API_KEY"])
print(f"requesty.ai, {args.model}")
for name, kw in variants.items():
    report(name, run(rq, args.model, args.n, **kw))

if args.direct:
    oa = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = args.model.split("/", 1)[-1]
    print(f"\napi.openai.com, {model}")
    for name, kw in list(variants.items())[:3]:
        report(name, run(oa, model, args.n, **kw))
