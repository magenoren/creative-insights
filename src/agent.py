"""
Stage 5: the agent. Claude investigates the pipeline's results with tools and
writes a campaign brief: group names, explanations, hypotheses, and a brief
for the creative team.

How an agent loop works
  1. We send Claude: a system prompt (role + rules + game profile), the tool
     schemas, and the conversation so far.
  2. Claude answers either with text, or with one or more tool calls
     (stop_reason = "tool_use").
  3. We run the requested tools in Python and send the results back as
     tool_result blocks. Back to step 1.
  4. Claude finishes by calling submit_brief with the structured brief.

Guardrails (why the output can be trusted)
  - Claude never sees raw data or computes statistics; tools return numbers
    produced by the statistical pipeline.
  - The brief must match a JSON schema and name only existing groups.
  - Grounding check: every number in a group's section must appear in a tool
    result about THAT group (its details, its genres, its funnel) or in the
    overview, allowing only for rounding. Invented numbers -> the brief is
    rejected and Claude must fix it (up to MAX_REVISIONS times). This is a
    coarse check: a made-up number can still slip through if it happens to
    match some real number for that group.
  - Explanations must be labelled as hypotheses with a confidence level.
  - A step limit bounds cost; every call and its token usage is logged.

Outputs (data/processed/agent/)
  campaign_brief.json   structured brief
  campaign_brief.md     readable brief, with the grounding report
  agent_trace.jsonl     every model call, tool call and token count

Run from the project root (needs ANTHROPIC_API_KEY, e.g. in a .env file):
    python -m src.agent
    python -m src.agent --dry-run      # scripted fake model, no API key, no cost
"""

import argparse
import hashlib
import json
import os
import re
import time

from src.agent_tools import SUBMIT_SCHEMA, TOOL_FUNCTIONS, TOOL_SCHEMAS, check_claim, get_overview
from src.paths import AGENT_DIR, CONTEXT_DIR

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_STEPS = 25          # model calls per run (cost ceiling)
MAX_TOKENS = 16000      # per model call (the brief itself is long)
MAX_REVISIONS = 2       # times a brief may be rejected for ungrounded numbers

SYSTEM_PROMPT = """You are a senior user-acquisition (UA) analyst for a mobile game studio.
A statistical pipeline has already analysed 3 months of creative-testing data and produced a
campaign plan: groups of source apps (one ROAS campaign each) and 4 creatives per group.
Your job is to explain the plan to the UA manager and the creative team, and to write a brief.

<game>
{game_profile}
</game>

<rules>
1. Numbers: use ONLY numbers returned by tools. Never calculate new numbers yourself and never
   estimate. Round percentages to whole numbers (14.6 -> 15%). A validator checks every number.
2. Facts vs. explanations: tool results are facts. Any "why" is a hypothesis. Give each hypothesis
   a confidence: high = the mechanism shows up consistently in several metrics or genres;
   medium = plausible and partly supported; low = speculative.
3. Explain with the funnel: does an element win on attention (hook, completion), on clicks (video
   vs end card), on conversion (CVR), or on user value (rewarded / interstitial ads per install)?
   RPM combines volume and value. Attention metrics matter only if they change clicks or installs.
4. The creative selection is decided by the statistics. Do not change it; you may flag concerns
   as watch-outs.
5. Investigate before writing: call get_overview, then get_group_details for EVERY group, and check
   key patterns with get_attribute_effects and get_funnel_metrics. Use get_creative_taxonomy to
   know what each element shows, get_fatigue for refresh plans and get_model_validation to say how
   much to trust the plan.
6. Audience: busy UA managers and creative producers. Be concrete and concise: keep each text
   field of the brief to 2-5 sentences.
7. Scope every claim. An effect seen in one genre, or in a group or all-genre average, often does
   not hold in every genre. Name the genres where a claim holds; use check_claim before any claim
   that spans several genres or a whole group.
8. Small effects: do not RECOMMEND producing or stopping an attribute value whose lift is under 5%
   or whose interval includes 0. But do EXPLAIN notable funnel trade-offs even when the net effect
   is small (e.g. an element that raises clicks but lowers conversion): the team should know why
   it does not pay off.
9. Networks: ROAS campaigns run per network. If networks differ in IPM or ROAS, say so and what it
   means for setting each network's ROAS target.
10. Lifts are relative to the genre's average creative. When one value is boosted (e.g. one end card
   works very well), the others look negative without being harmful: say "X beats Y", not "Y hurts".
11. The creative team's produce_more / stop_producing lists are structured. Each item is validated
   with check_claim in every genre it names; items that do not hold are rejected.
12. Finish by calling submit_brief. If it is rejected, fix exactly what the validator lists.
</rules>"""

# identifies the exact prompt + tools a brief was written with, so evaluation
# scores can be compared across prompt versions (see evaluation/eval_agent.py)
PROMPT_VERSION = hashlib.sha256((SYSTEM_PROMPT + json.dumps(TOOL_SCHEMAS + [SUBMIT_SCHEMA], sort_keys=True))
                                .encode()).hexdigest()[:8]

NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+\u2212]?\d+(?:\.\d+)?")


# ---------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------
def numbers_in(text: str) -> list[float]:
    return [abs(float(m.replace("\u2212", "-"))) for m in NUMBER.findall(text)]


def relevant(output: dict, group: str | None, genres: dict) -> bool:
    """Is this tool result about the given group? (group=None: brief-wide text -> everything)"""
    if group is None or group == "Discovery":
        return True
    inp = output["input"]
    if output["name"] in ("get_overview", "get_creative_taxonomy"):
        return True
    if inp.get("app_group"):
        return inp["app_group"] == group
    if inp.get("genre"):
        return inp["genre"] in genres[group]
    return True                     # unfiltered effects / funnel cover every group


def allowed_numbers(outputs: list[dict], group: str | None, genres: dict) -> set[float]:
    return {x for o in outputs if relevant(o, group, genres) for x in numbers_in(o["text"])}


def strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)
    elif isinstance(obj, str):
        yield obj


def check_numbers(obj, allowed: set[float]) -> list[float]:
    bad = []
    for text in strings(obj):
        for n in numbers_in(text):
            if n <= 10 and n == int(n):          # small counts ("4 creatives", "2 networks")
                continue
            tol = 0.5 if n == int(n) else 0.05   # whole numbers may be rounded; decimals must match
            if not any(abs(n - a) <= tol for a in allowed):
                bad.append(n)
    return bad


def ungrounded(brief: dict, outputs: list[dict], genres: dict) -> list[str]:
    """Numbers that appear in no relevant tool result, labelled by where they were found."""
    problems = []
    for g in brief.get("groups", []):
        name = g.get("app_group")
        bad = check_numbers(g, allowed_numbers(outputs, name if name in genres else None, genres))
        problems += [f"{x:g} (in '{name}')" for x in sorted(set(bad))]
    rest = {k: v for k, v in brief.items() if k != "groups"}
    problems += [f"{x:g} (in creative brief / caveats)"
                 for x in sorted(set(check_numbers(rest, allowed_numbers(outputs, None, genres))))]
    return problems


def validate(brief: dict, groups: list[str]) -> list[str]:
    problems = []
    for key in ("groups", "creative_team_brief", "caveats"):
        if key not in brief:
            problems.append(f"missing field '{key}'")
    seen = [g.get("app_group") for g in brief.get("groups", [])]
    for g in seen:
        if g not in groups:
            problems.append(f"unknown app_group '{g}' (valid: {groups})")
    for g in groups:
        if g not in seen:
            problems.append(f"app_group '{g}' is missing from the brief")
    for g in brief.get("groups", []):
        if not g.get("hypotheses"):
            problems.append(f"group '{g.get('app_group')}' has no hypotheses")
    # every structured recommendation must hold in every genre it names
    ctb = brief.get("creative_team_brief", {})
    for key, direction in (("produce_more", "positive"), ("stop_producing", "negative")):
        for rec in ctb.get(key, []) or []:
            if not isinstance(rec, dict) or not rec.get("genres"):
                problems.append(f"{key}: each item must be an object with attribute, value, genres, metric, reason")
                continue
            res = check_claim(rec["attribute"], rec["value"], rec["genres"], rec.get("metric", "RPM"), direction)
            if "error" in res:
                problems.append(f"{key} {rec['attribute']}={rec['value']}: {res['error']}")
            elif res["overall"] != "holds in every genre":
                detail = "; ".join(f"{g} {d['lift_pct']:+.1f}% {d['ci90_pct']}" for g, d in res["by_genre"].items()
                                   if d["verdict"] != "holds")
                problems.append(f"{key} {rec['attribute']}={rec['value']} on {rec.get('metric', 'RPM')} "
                                f"{res['overall']} ({detail}). Remove those genres or the item.")
    return problems


# ---------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------
def run_agent(client, model: str) -> dict:
    game_profile = (CONTEXT_DIR / "game_profile.md").read_text(encoding="utf-8")
    overview = get_overview()["groups"]
    groups = [g["app_group"] for g in overview]
    genres = {g["app_group"]: g["genres"] if isinstance(g["genres"], list) else [] for g in overview}
    messages = [{"role": "user", "content":
                 "Investigate the campaign plan with your tools and submit the campaign brief."}]
    tool_outputs, trace = [], []
    usage = {"input_tokens": 0, "output_tokens": 0}
    brief, warnings, revisions, nudged = None, [], 0, False
    AGENT_DIR.mkdir(parents=True, exist_ok=True)

    for step in range(1, MAX_STEPS + 1):
        t0 = time.time()
        response = client.messages.create(
            model=model, max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT.format(game_profile=game_profile),
            tools=TOOL_SCHEMAS + [SUBMIT_SCHEMA], messages=messages)
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        messages.append({"role": "assistant", "content": response.content})

        calls = [b for b in response.content if b.type == "tool_use"]
        trace.append({"step": step, "stop_reason": response.stop_reason, "seconds": round(time.time() - t0, 1),
                      "tool_calls": [{"name": c.name, "input": c.input} for c in calls],
                      "text": " ".join(b.text for b in response.content if b.type == "text")[:500],
                      "usage": {"in": response.usage.input_tokens, "out": response.usage.output_tokens}})
        print(f"step {step}: {response.stop_reason:<9} "
              f"{', '.join(c.name for c in calls) or '(text)'}")

        # Every tool_use block MUST be answered by a tool_result in the next message,
        # whatever the stop_reason - otherwise the API rejects the next request.
        if calls:
            truncated = response.stop_reason == "max_tokens"
            results = []
            for call in calls:
                if truncated and call is calls[-1]:
                    # the output limit cut this call off mid-way: its input is incomplete
                    content, is_error = ("Your response hit the output token limit and this tool call was "
                                         "cut off. Call it again, with shorter text in every field."), True
                elif call.name == "submit_brief":
                    problems = validate(call.input, groups)
                    bad = ungrounded(call.input, tool_outputs, genres)
                    if bad and revisions < MAX_REVISIONS:
                        problems.append(f"these numbers do not appear in any tool result: {bad[:10]}. "
                                        "Use only numbers from tools, or remove them.")
                    elif bad:
                        warnings.append(f"Ungrounded numbers left after {MAX_REVISIONS} revisions: {bad}")
                    if problems:
                        revisions += 1
                        content, is_error = "Brief rejected:\n- " + "\n- ".join(problems), True
                    else:
                        brief, content, is_error = call.input, "Brief accepted.", False
                else:
                    fn = TOOL_FUNCTIONS.get(call.name)
                    try:
                        out = fn(**call.input) if fn else {"error": f"unknown tool {call.name}"}
                    except TypeError as e:          # wrong arguments from the model
                        out = {"error": str(e)}
                    content, is_error = json.dumps(out, default=str), "error" in out
                    tool_outputs.append({"name": call.name, "input": call.input, "text": content})
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
            if brief is not None:
                break
        elif response.stop_reason == "max_tokens":   # cut off while writing plain text
            messages.append({"role": "user", "content": "You hit the output limit. Continue concisely "
                                                        "and finish by calling submit_brief."})
        elif not nudged:            # ended with text instead of submitting: remind once
            nudged = True
            messages.append({"role": "user", "content": "Please submit the brief by calling submit_brief."})
        else:
            break

    with open(AGENT_DIR / "agent_trace.jsonl", "w", encoding="utf-8") as f:
        for t in trace:
            f.write(json.dumps(t, default=str) + "\n")
    if brief is None:
        raise RuntimeError(f"No accepted brief after {len(trace)} steps; see agent_trace.jsonl")
    return {"brief": brief, "warnings": warnings, "steps": len(trace), "revisions": revisions,
            "usage": usage, "model": model, "prompt_version": PROMPT_VERSION}


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------
def render(result: dict) -> str:
    b = result["brief"]
    overview = {g["app_group"]: g for g in get_overview()["groups"]}
    lines = ["# Campaign brief", "",
             f"_Written by {result['model']} (prompt {result.get('prompt_version', 'n/a')}) from the statistical pipeline's results "
             f"({result['steps']} model calls, {result['revisions']} rejected drafts)._", ""]
    for g in b["groups"]:
        o = overview[g["app_group"]]
        lines += [f"## {g['name']}", f"_{g['app_group']}: {o['n_apps']} apps, "
                  f"{o['install_share_pct']:.0f}% of installs; creatives: {', '.join(o['creatives_in_order'])}_", "",
                  f"**Audience.** {g['audience_summary']}", "",
                  f"**Why these creatives.** {g['why_these_creatives']}", "", "**Hypotheses**", ""]
        for h in g["hypotheses"]:
            lines += [f"- **[{h['confidence']}]** {h['statement']}",
                      f"  - Evidence: {h['evidence']}", f"  - Test: {h['how_to_test']}"]
        if g.get("refresh_plan"):
            lines += ["", f"**Refresh plan.** {g['refresh_plan']}"]
        if g["watch_outs"]:
            lines += ["", "**Watch-outs**", ""] + [f"- {w}" for w in g["watch_outs"]]
        lines.append("")
    c = b["creative_team_brief"]
    lines += ["## Brief for the creative team", "", c["summary"], ""]
    for title, key in (("Produce more", "produce_more"), ("Stop producing", "stop_producing")):
        if c[key]:
            lines += [f"**{title}**", ""] + [
                f"- **{r['attribute']} = {r['value']}** ({', '.join(r['genres'])}; {r['metric']}): {r['reason']}"
                for r in c[key]] + [""]
    if c["test_next"]:
        lines += ["**Test next**", ""] + [f"- {x}" for x in c["test_next"]] + [""]
    lines += ["## Caveats", ""] + [f"- {x}" for x in b["caveats"]] + [""]
    lines += ["## Grounding check", ""]
    lines += ([f"- {w}" for w in result["warnings"]] if result["warnings"]
              else ["- Every number in this brief appears in a tool result."])
    u = result["usage"]
    lines += ["", f"_Tokens: {u['input_tokens']:,} in, {u['output_tokens']:,} out._"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Write the campaign brief with Claude.")
    parser.add_argument("--model", default=os.getenv("CLAUDE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--dry-run", action="store_true", help="scripted fake model, no API call")
    args = parser.parse_args()

    if args.dry_run:
        from src.agent_dry_run import FakeClient
        client, model = FakeClient(), "dry-run (scripted)"
    else:
        from dotenv import load_dotenv
        import anthropic
        load_dotenv()                                   # reads ANTHROPIC_API_KEY from .env
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set. Put it in a .env file (see README) "
                             "or run with --dry-run.")
        client, model = anthropic.Anthropic(), args.model

    result = run_agent(client, model)
    with open(AGENT_DIR / "campaign_brief.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    (AGENT_DIR / "campaign_brief.md").write_text(render(result), encoding="utf-8")
    # archive every brief, so any of them can be re-scored later
    archive = AGENT_DIR / "briefs"
    archive.mkdir(exist_ok=True)
    stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{result['prompt_version']}"
    with open(archive / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    (archive / f"{stem}.md").write_text(render(result), encoding="utf-8")
    u = result["usage"]
    print(f"\nBrief accepted after {result['steps']} steps ({result['revisions']} rejected drafts); "
          f"tokens {u['input_tokens']:,} in / {u['output_tokens']:,} out.")
    if result["warnings"]:
        print("WARNINGS:", result["warnings"])
    print(f"Written to {AGENT_DIR}")


if __name__ == "__main__":
    main()
