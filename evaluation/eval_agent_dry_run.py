"""Fake judge for `python -m evaluation.eval_agent --dry-run`: fixed answers, no API call."""

from types import SimpleNamespace as NS

SAMPLE_CLAIMS = [
    {"quote": "plane_upgrades wins in Merge", "attribute": "concept", "value": "plane_upgrades",
     "genres": ["Merge"], "metric": "RPM", "direction": "positive", "scope": "each_genre"},
    {"quote": "group-level lift for plane_upgrades is +8% RPM", "attribute": "concept", "value": "plane_upgrades",
     "genres": ["Casino", "Hypercasual", "Match-3", "Merge", "RPG", "Sandbox", "Shooter", "Tycoon"],
     "metric": "RPM", "direction": "positive", "scope": "aggregate"},
    {"quote": "plane_collection end card for Hypercasual", "attribute": "end_card", "value": "plane_collection",
     "genres": ["Merge", "Hypercasual"], "metric": "unspecified", "direction": "positive", "scope": "each_genre"},
]


class _Messages:
    def create(self, **kwargs):
        tool = kwargs["tools"][0]["name"]
        if tool == "record_claims":
            inp = {"claims": SAMPLE_CLAIMS}
        else:
            ids = [f"E{i}" for i in range(1, 12)]
            inp = {"scores": [{"effect_id": e, "mentioned": False, "direction_correct": False,
                               "mechanism": "absent", "fell_for_trap": False,
                               "comment": "dry run"} for e in ids]}
        block = NS(type="tool_use", id="fake", name=tool, input=inp)
        return NS(content=[block], stop_reason="tool_use", usage=NS(input_tokens=0, output_tokens=0))


class FakeJudge:
    def __init__(self):
        self.messages = _Messages()
