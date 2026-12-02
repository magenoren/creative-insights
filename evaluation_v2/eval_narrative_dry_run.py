"""Fake judge for `python -m evaluation_v2.eval_narrative --dry-run`: fixed answers, no API call."""
from types import SimpleNamespace as NS


class _M:
    def create(self, **kw):
        name = kw["tools"][0]["name"]
        if name == "record_claims":
            inp = {"claims": [{"quote": "plane_upgrades wins on user value in T1", "attribute": "concept",
                               "value": "plane_upgrades", "dimension": "tier", "slices": ["T1"], "metric": "RPI",
                               "direction": "positive"},
                              {"quote": "near_crash works through conversion", "attribute": "intro", "value": "near_crash",
                               "dimension": "platform", "slices": ["android", "ios"], "metric": "CVR", "direction": "positive"}]}
        else:
            inp = {"scores": [{"effect_id": f"T{i}", "mentioned": False, "direction_correct": False, "mechanism": "absent",
                               "fell_for_trap": False, "comment": "dry run"} for i in range(1, 11)],
                   "plan_faithful": True, "faithfulness_issues": []}
        return NS(content=[NS(type="tool_use", id="f", name=name, input=inp)], stop_reason="tool_use",
                  usage=NS(input_tokens=0, output_tokens=0))


class FakeJudge:
    messages = _M()
