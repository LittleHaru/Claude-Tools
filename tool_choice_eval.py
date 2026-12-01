"""
Tool-choice eval: does the agent pick the right tool for each question?

For each test question we send ONE request with both tools and record which
tool(s) Claude asks for on its first turn. Tools are never executed, so this
only measures the *choice* - and stays cheap (one short request per case).

Run (needs ANTHROPIC_API_KEY; ~15 cases ≈ a few cents on Opus, far less on Haiku):
    python tool_choice_eval.py                  # tools as written
    python tool_choice_eval.py --variant vague  # same tools, one-line descriptions
    python tool_choice_eval.py --variant both --model claude-haiku-5-5

Comparing variants shows how much of the agent's accuracy comes from the
descriptions rather than the tool names.
"""

import argparse
import copy

import anthropic

import weather_agent

# Each case: question -> list of acceptable answers. An answer is the SET of
# tool names called on the first turn; frozenset() means "no tool should be called".
NONE = frozenset()
W = frozenset({"get_weather"})
F = frozenset({"get_forecast"})
WF = frozenset({"get_weather", "get_forecast"})
A = frozenset({"get_air_quality"})
WA = frozenset({"get_weather", "get_air_quality"})

CASES = [
    # Clear-cut: present vs future
    ("Is it raining in Kuala Lumpur right now?", [W]),
    ("Will it rain tomorrow in Penang?", [F]),
    ("What's the weather this weekend in Tokyo?", [F]),
    ("Should I bring an umbrella today in Sibu?", [W]),
    # Boundary cases: phrasing that blurs "today" vs "later"
    ("How cold will it get in Ipoh tonight?", [W]),
    ("Can I hang my laundry out this afternoon in Shah Alam?", [W]),
    ("I'm flying to London next Tuesday for 4 days, what should I pack?", [F]),
    ("Weather in Paris today and tomorrow?", [WF]),
    ("Is Friday a good day for a beach trip in Langkawi?", [F]),
    # Neither tool fits: the agent should say so instead of calling something
    ("Was it cold in Berlin last week?", [NONE]),
    ("What will the weather be in Seattle in 2 months?", [NONE]),
    ("What's the capital of Malaysia?", [NONE]),
    # Parallel calls: one place per call
    ("Compare the weather in Rome and Madrid right now.", [W]),
    # Air quality: topic boundary with the weather tools
    ("Is the haze bad in Kuala Lumpur today?", [A]),
    ("What's the PM2.5 level in Delhi right now?", [A]),
    ("Is it a good idea to go jogging outside in Shah Alam now?", [WA]),
    # Vague: either reading is defensible
    ("What's the weather like in Bangkok?", [W, WF]),
]


def vague_tools() -> list[dict]:
    """Same names and schemas, but descriptions stripped to one line."""
    tools = copy.deepcopy(weather_agent.TOOLS)
    tools[0]["description"] = "Gets weather."
    tools[1]["description"] = "Gets forecast."
    tools[2]["description"] = "Gets air quality."
    return tools


VARIANTS = {"good": weather_agent.TOOLS, "vague": vague_tools()}


def tools_chosen(client: anthropic.Anthropic, model: str, tools: list[dict], question: str):
    response = client.beta.messages.create(
        model=model,
        max_tokens=4000,
        system=weather_agent.SYSTEM_PROMPT,
        tools=tools,
        messages=[{"role": "user", "content": question}],
        **(
            # Server-side refusal fallback; not available on every model.
            {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
            if model.startswith(("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable"))
            else {}
        ),
    )
    if response.stop_reason == "refusal":
        return None, "[refused]"
    calls = [b for b in response.content if b.type == "tool_use"]
    names = frozenset(b.name for b in calls)
    detail = ", ".join(f"{b.name}({b.input})" for b in calls) or "(no tool)"
    return names, detail


def run(variant: str, model: str) -> int:
    client = anthropic.Anthropic()
    tools = VARIANTS[variant]
    passed = 0
    print(f"\n=== variant: {variant} | model: {model} ===")
    for question, acceptable in CASES:
        names, detail = tools_chosen(client, model, tools, question)
        ok = names in acceptable
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      -> {detail}")
        if not ok:
            want = " or ".join("+".join(sorted(a)) if a else "no tool" for a in acceptable)
            print(f"      expected: {want}")
    print(f"--- {variant}: {passed}/{len(CASES)} correct ---")
    return passed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["good", "vague", "both"], default="good")
    p.add_argument("--model", default=weather_agent.MODEL)
    args = p.parse_args()
    variants = ["good", "vague"] if args.variant == "both" else [args.variant]
    scores = {v: run(v, args.model) for v in variants}
    if len(scores) > 1:
        print("\nSummary:", ", ".join(f"{v} {s}/{len(CASES)}" for v, s in scores.items()))
