"""Scripted fake Claude for `python -m src_v2.agent --dry-run`: tests the plumbing, no API call.
Script: overview -> five tools at once -> element effects -> a draft that must be REJECTED
(an unverifiable guideline and an invented number) -> a valid draft. Checks the tool_result protocol."""

from types import SimpleNamespace as NS

from src_v2.agent_tools import _plan, check_claim


def _tool(i, name, **inp):
    return NS(type="tool_use", id=f"t{i}_{name}", name=name, input=inp)


def _resp(blocks, stop="tool_use"):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=0, output_tokens=0))


def _narrative(bad: bool) -> dict:
    p = _plan(); s = p["summary"]
    good = {"attribute": "length", "value": "60s", "dimension": "platform", "slices": ["android"],
            "metric": "RPM", "direction": "negative", "guideline": "Avoid 60s cuts for Android (dry run)."}
    assert check_claim("length", "60s", "platform", ["android"], "RPM", "negative")["overall"] == "holds in every slice"
    guidelines = [good] + ([{**good, "value": "15s", "direction": "negative", "guideline": "invalid (dry run)"}] if bad else [])
    return {"plan_summary": {"headline": f"Dry run: {s['creative_removals']} removals, {s['tests']} tests.",
                             "key_actions": [f"{s['new_briefs']} new briefs"] + (["ROAS up 93.17%"] if bad else []),
                             "why_now": "Dry run.", "risks": ["Dry run."]},
            "sections": {"campaign_changes": "Dry run.", "new_campaigns": "Dry run.", "tests": "Dry run."},
            "creative_brief": {"intro": "Dry run.", "general_guidelines": guidelines,
                               "briefs": [{"brief": b["brief"], "title": b["concept"], "what_to_make": "Dry run.",
                                           "why": "Dry run."} for b in p["briefs"]]},
            "caveats": ["Dry run: text generated mechanically."]}


def _check_protocol(messages):
    for i, m in enumerate(messages[:-1]):
        if m["role"] != "assistant":
            continue
        ids = {b.id for b in m["content"] if getattr(b, "type", None) == "tool_use"}
        nxt = messages[i + 1]["content"]
        done = {b["tool_use_id"] for b in nxt if isinstance(b, dict)} if isinstance(nxt, list) else set()
        if ids - done:
            raise RuntimeError(f"messages.{i + 1}: tool_use without tool_result: {ids - done}")


class _Messages:
    step = 0

    def create(self, **kw):
        _check_protocol(kw["messages"])
        self.step += 1
        if self.step == 1:
            return _resp([_tool(1, "get_plan_overview")])
        if self.step == 2:
            return _resp([_tool(2, n) for n in ("get_campaign_changes", "get_new_campaigns", "get_tests",
                                                "get_briefs", "get_test_funnel")])
        if self.step == 3:
            return _resp([_tool(3, "get_element_effects", dimension="tier", slice="T1"),
                          _tool(4, "get_element_effects", dimension="platform", slice="android")])
        if self.step == 4:
            return _resp([_tool(5, "submit_plan_narrative", **_narrative(bad=True))])
        return _resp([_tool(6, "submit_plan_narrative", **_narrative(bad=False))])


class FakeClient:
    messages = _Messages()
