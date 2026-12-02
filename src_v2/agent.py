"""
The v3 plan agent: Claude turns the rule-based 4-week plan (src_v2/plan.py) into
  1. a plan summary for the UA team (what we do, why, risks), and
  2. a creative brief for producers (a production brief per new creative + general guidelines).
The rules decide; Claude explains. Same loop and guardrails as the v1 agent (src/agent.py):
  - read-only tools return the numbers; Claude never computes them
  - all new briefs must be covered, each exactly once
  - every general guideline is checked with check_claim against this year's element effects
  - every number in the text must appear in some tool result (coarse check, see src/agent.py)
  - every tool_use is answered with a tool_result, also when the output is cut off

Outputs (outputs_v3/plan/): plan_narrative.md, plan_narrative.json, agent_trace.jsonl, and a
"Narrative" tab added to creative_plan.xlsx. Every run is archived in outputs_v3/plan/narratives/.

Run from the project root (UA_VERSION=v3; needs ANTHROPIC_API_KEY in .env):
    python -m src_v2.agent
    python -m src_v2.agent --dry-run      # scripted fake model, no API call
"""

import argparse
import hashlib
import json
import os
import time

from src.agent import check_numbers, numbers_in
from src_v2.agent_tools import SUBMIT_SCHEMA, TOOL_FUNCTIONS, TOOL_SCHEMAS, _plan, check_claim
from src_v2.paths import OUT, ROOT

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_STEPS, MAX_TOKENS, MAX_REVISIONS = 25, 16000, 2
PLAN_DIR = OUT / "plan"

SYSTEM_PROMPT = """You are a senior UA lead at a mobile game studio. A rule-based system has produced next month's
CREATIVE plan from this year's analysis: changes to existing ROAS campaigns, new whitelist campaigns, tests, and
new creative briefs. Your job: write (1) a plan summary for the UA team and (2) a creative brief for producers.

<game>
{game_profile}
</game>

<rules>
1. The plan's decisions are fixed. Explain them; never change, add or drop actions. You may flag risks.
2. Numbers: use ONLY numbers returned by tools; never calculate new ones. Round percentages to whole numbers.
3. Facts vs. explanations: tool results are facts; any "why" is a hypothesis - say so.
4. Explain with the funnel: clicks (CTR), conversion (CVR), user value (revenue per install), and RPM, which
   combines volume and value and is what ROAS campaigns pay for. Attention without installs or value is not a win.
5. Scope every claim to where it holds (tier, platform, network, app genre). Use check_claim before any general
   guideline; guidelines are validated with it. Do not turn effects under 5% into guidelines.
6. Lifts are relative to the average value of the same attribute: say "X beats Y", not "Y hurts".
7. Briefs: cover every new brief exactly once. Tell producers concretely what to make, using the attribute
   descriptions. Learning briefs exist to answer an open question - say which.
8. Audience: busy UA managers and creative producers. Concrete and concise: 2-5 sentences per text field.
9. Investigate first (overview, changes, new campaigns, tests, briefs, element effects for T1 and both platforms,
   test funnel), then call submit_plan_narrative. If rejected, fix exactly what is listed.
</rules>"""

PROMPT_VERSION = hashlib.sha256((SYSTEM_PROMPT + json.dumps(TOOL_SCHEMAS + [SUBMIT_SCHEMA], sort_keys=True))
                                .encode()).hexdigest()[:8]


# ---------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------
def validate(narr: dict, tool_texts: list) -> tuple[list, list]:
    problems = []
    for key in ("plan_summary", "sections", "creative_brief", "caveats"):
        if key not in narr:
            problems.append(f"missing field '{key}'")
    want = {b["brief"] for b in _plan()["briefs"]}
    got = [b.get("brief") for b in narr.get("creative_brief", {}).get("briefs", [])]
    if set(got) != want or len(got) != len(set(got)):
        problems.append(f"briefs must cover exactly {sorted(want)} once each; got {got}")
    for g in narr.get("creative_brief", {}).get("general_guidelines", []):
        res = check_claim(g["attribute"], g["value"], g["dimension"], g["slices"], g["metric"], g["direction"])
        if "error" in res:
            problems.append(f"guideline {g['attribute']}={g['value']}: {res['error']}")
        elif res["overall"] != "holds in every slice":
            bad = {s: d for s, d in res["by_slice"].items() if not d["holds"]}
            problems.append(f"guideline {g['attribute']}={g['value']} ({g['metric']}, {g['direction']}) does not hold in "
                            f"{list(bad)}: {bad}. Narrow the slices or drop it.")
    allowed = {x for t in tool_texts for x in numbers_in(t)}
    ungrounded = sorted(set(check_numbers(narr, allowed)))
    return problems, ungrounded


# ---------------------------------------------------------------------
# Loop (as in src/agent.py)
# ---------------------------------------------------------------------
def run_agent(client, model: str) -> dict:
    game = (ROOT / "context" / "game_profile.md").read_text(encoding="utf-8")
    messages = [{"role": "user", "content": "Investigate the plan with your tools and submit the plan narrative."}]
    texts, trace, usage = [], [], {"input_tokens": 0, "output_tokens": 0}
    narr, warnings, revisions, nudged = None, [], 0, False
    for step in range(1, MAX_STEPS + 1):
        t0 = time.time()
        resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT.format(game_profile=game),
                                      tools=TOOL_SCHEMAS + [SUBMIT_SCHEMA], messages=messages)
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        trace.append({"step": step, "stop_reason": resp.stop_reason, "seconds": round(time.time() - t0, 1),
                      "tool_calls": [{"name": c.name, "input": c.input} for c in calls]})
        print(f"step {step}: {resp.stop_reason:<9} {', '.join(c.name for c in calls) or '(text)'}")
        if calls:
            results = []
            for call in calls:
                if resp.stop_reason == "max_tokens" and call is calls[-1]:
                    content, err = "Cut off at the output limit. Call it again with shorter text.", True
                elif call.name == "submit_plan_narrative":
                    problems, bad = validate(call.input, texts)
                    if bad and revisions < MAX_REVISIONS:
                        problems.append(f"these numbers appear in no tool result: {bad[:10]}. Use tool numbers or remove them.")
                    elif bad:
                        warnings.append(f"ungrounded numbers left after {MAX_REVISIONS} revisions: {bad}")
                    if problems:
                        revisions += 1
                        content, err = "Narrative rejected:\n- " + "\n- ".join(problems), True
                    else:
                        narr, content, err = call.input, "Narrative accepted.", False
                else:
                    fn = TOOL_FUNCTIONS.get(call.name)
                    try:
                        out = fn(**call.input) if fn else {"error": f"unknown tool {call.name}"}
                    except TypeError as e:
                        out = {"error": str(e)}
                    content, err = json.dumps(out, default=str), "error" in out
                    texts.append(content)
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": err})
            messages.append({"role": "user", "content": results})
            if narr is not None:
                break
        elif resp.stop_reason == "max_tokens":
            messages.append({"role": "user", "content": "You hit the output limit. Continue concisely and submit."})
        elif not nudged:
            nudged = True
            messages.append({"role": "user", "content": "Please submit by calling submit_plan_narrative."})
        else:
            break
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    with open(PLAN_DIR / "agent_trace.jsonl", "w", encoding="utf-8") as f:
        for t in trace:
            f.write(json.dumps(t, default=str) + "\n")
    if narr is None:
        raise RuntimeError("No accepted narrative; see agent_trace.jsonl")
    return {"narrative": narr, "warnings": warnings, "steps": len(trace), "revisions": revisions,
            "usage": usage, "model": model, "prompt_version": PROMPT_VERSION}


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------
def render(res: dict) -> str:
    n = res["narrative"]
    s, cb = n["plan_summary"], n["creative_brief"]
    L = ["# Creative plan: next 4 weeks", "",
         f"_Written by {res['model']} (prompt {res['prompt_version']}) from the rule-based plan; "
         f"{res['steps']} model calls, {res['revisions']} rejected drafts._", "",
         f"**{s['headline']}**", "", "## Key actions", ""] + [f"- {x}" for x in s["key_actions"]]
    L += ["", "## Why now", "", s["why_now"], "", "## Risks", ""] + [f"- {x}" for x in s["risks"]]
    L += ["", "## The plan in detail", "", "### Changes to existing campaigns", "", n["sections"]["campaign_changes"],
          "", "### New whitelist campaigns", "", n["sections"]["new_campaigns"], "", "### Tests", "", n["sections"]["tests"],
          "", "# Creative brief for producers", "", cb["intro"], ""]
    for b in cb["briefs"]:
        L += [f"## {b['brief']}: {b['title']}", "", f"**What to make.** {b['what_to_make']}", "", f"**Why.** {b['why']}", ""]
    if cb["general_guidelines"]:
        L += ["## General guidelines (checked against this year's data)", ""]
        L += [f"- {g['guideline']}" for g in cb["general_guidelines"]]
    L += ["", "## Caveats", ""] + [f"- {x}" for x in n["caveats"]]
    L += ["", "## Guardrail check", ""] + ([f"- {w}" for w in res["warnings"]] or
                                         ["- All briefs covered, all guidelines verified, every number found in a tool result."])
    u = res["usage"]
    L += ["", f"_Tokens: {u['input_tokens']:,} in, {u['output_tokens']:,} out._"]
    return "\n".join(L)


def add_to_workbook(md: str):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font
    path = PLAN_DIR / "creative_plan.xlsx"
    wb = load_workbook(path)
    if "Narrative" in wb.sheetnames:
        del wb["Narrative"]
    ws = wb.create_sheet("Narrative", 1)
    ws.column_dimensions["A"].width = 120
    for i, line in enumerate(md.splitlines(), start=1):
        c = ws.cell(row=i, column=1, value=line.lstrip("#").strip() if line.startswith("#") else line)
        c.font = Font(name="Arial", bold=line.startswith("#"), size=13 if line.startswith("# ") else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description="Write the plan narrative with Claude.")
    ap.add_argument("--model", default=os.getenv("CLAUDE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        from src_v2.agent_dry_run import FakeClient
        client, model = FakeClient(), "dry-run (scripted)"
    else:
        from dotenv import load_dotenv
        import anthropic
        load_dotenv()
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set (.env), or use --dry-run.")
        client, model = anthropic.Anthropic(), args.model
    res = run_agent(client, model)
    md = render(res)
    (PLAN_DIR / "plan_narrative.md").write_text(md, encoding="utf-8")
    with open(PLAN_DIR / "plan_narrative.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str)
    arch = PLAN_DIR / "narratives"
    arch.mkdir(exist_ok=True)
    stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{res['prompt_version']}"
    (arch / f"{stem}.md").write_text(md, encoding="utf-8")
    add_to_workbook(md)
    u = res["usage"]
    print(f"\nAccepted after {res['steps']} steps ({res['revisions']} rejected drafts); tokens {u['input_tokens']:,} in / "
          f"{u['output_tokens']:,} out.\nWritten: {PLAN_DIR / 'plan_narrative.md'} and a Narrative tab in creative_plan.xlsx")
    if res["warnings"]:
        print("WARNINGS:", res["warnings"])


if __name__ == "__main__":
    main()
