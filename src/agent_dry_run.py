"""
A scripted stand-in for the Anthropic client, so the agent loop can be tested
without an API key or cost:  python -m src.agent --dry-run

It mimics the shape of real API responses (content blocks, stop_reason, usage)
and plays a fixed script:
  1. get_overview
  2. get_group_details for every group (several tool calls in one response)
  3. get_creative_taxonomy + get_funnel_metrics
  4. a submit_brief cut off by the output limit (stop_reason "max_tokens")
  5. submit_brief containing an INVENTED number -> must be rejected by the guardrail
  6. submit_brief built only from tool numbers -> accepted
It also checks the message protocol like the real API: every tool_use block must
be answered by a tool_result in the next message.
The text is mechanical: the point is to exercise the plumbing, not to write well.
"""

from types import SimpleNamespace as NS

from src.agent_tools import get_group_details, get_overview


def _tool(i, name, **inp):
    return NS(type="tool_use", id=f"call_{i}_{name}", name=name, input=inp)


def _response(blocks, stop="tool_use"):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=0, output_tokens=0))


def _recs(direction: str) -> list:
    """One recommendation per direction, taken from a real finding so it passes validation."""
    import pandas as pd
    from src.paths import PROCESSED_DIR
    f = pd.read_csv(PROCESSED_DIR / "attribute_findings.csv")
    f = f[(f["metric"] == "RPM") & ((f["lift"] > 0) if direction == "positive" else (f["lift"] < 0))]
    if f.empty:
        return []
    r = f.iloc[0]
    return [{"attribute": r["attribute"], "value": r["value"], "genres": [r["genre"]], "metric": "RPM",
             "reason": "Dry run."}]


def _brief(invent: bool) -> dict:
    groups = []
    for g in get_overview()["groups"]:
        d = get_group_details(g["app_group"])
        top = d["creatives"][0]
        rec = d["recommendations"][0] if d["recommendations"] else None
        why = (f"The top creative {top['creative_id']} ({top['concept']}, {top['length']}) has RPM "
               f"{top['rpm_vs_group_avg_pct']:+.0f}% vs. the group's average creative.")
        if rec:
            why += f" Recommendation: {rec['action']} {rec['attribute']} = {rec['value']} (RPM {rec['rpm_lift_pct']:+.0f}%)."
        if invent:
            why += " This should lift ROAS by 99%."          # not in any tool result
        groups.append({
            "app_group": g["app_group"], "name": f"Group: {g['app_group'][:20]}",
            "audience_summary": "Players of the genres listed for this group.",
            "why_these_creatives": why,
            "hypotheses": [{"statement": f"{top['concept']} fits this audience.",
                            "evidence": f"RPM {top['rpm_vs_group_avg_pct']:+.0f}%, ROAS {top['roas_vs_group_avg_pct']:+.0f}%.",
                            "confidence": "medium", "how_to_test": "Holdout test vs. network optimisation."}],
            "refresh_plan": f"Refresh after about {top['refresh_after_weeks']} weeks.",
            "watch_outs": ["Dry run: text is generated mechanically."],
        })
    return {"groups": groups,
            "creative_team_brief": {"summary": "Dry run.", "produce_more": _recs("positive"),
                                    "stop_producing": _recs("negative"), "test_next": []},
            "caveats": ["Dry run: no real model was called."]}


def _check_protocol(messages: list):
    """Raise like the API if a tool_use is not answered in the next message."""
    for i, msg in enumerate(messages[:-1]):
        if msg["role"] != "assistant":
            continue
        ids = {b.id for b in msg["content"] if getattr(b, "type", None) == "tool_use"}
        nxt = messages[i + 1]["content"]
        answered = {b["tool_use_id"] for b in nxt if isinstance(b, dict) and b.get("type") == "tool_result"} \
            if isinstance(nxt, list) else set()
        if ids - answered:
            raise RuntimeError(f"messages.{i + 1}: tool_use ids without tool_result: {ids - answered}")


class _Messages:
    def __init__(self):
        self.step = 0

    def create(self, **kwargs):
        _check_protocol(kwargs["messages"])
        self.step += 1
        groups = [g["app_group"] for g in get_overview()["groups"]]
        if self.step == 1:
            return _response([_tool(1, "get_overview")])
        if self.step == 2:
            return _response([_tool(2 + i, "get_group_details", app_group=g) for i, g in enumerate(groups)])
        if self.step == 3:
            return _response([_tool(20, "get_creative_taxonomy"),
                              _tool(21, "get_funnel_metrics", attribute="concept", app_group=groups[0])])
        if self.step == 4:                                   # cut off mid tool call
            return _response([_tool(25, "submit_brief")], stop="max_tokens")
        if self.step == 5:
            return _response([_tool(30, "submit_brief", **_brief(invent=True))])
        return _response([_tool(40, "submit_brief", **_brief(invent=False))])


class FakeClient:
    def __init__(self):
        self.messages = _Messages()
