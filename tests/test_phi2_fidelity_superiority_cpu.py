from copy import deepcopy

from analyses.phi2_fidelity_superiority_audit import summarize
from experiments.phi2_fidelity_superiority_protocol import GROUPS_PER_TEMPLATE, TEMPLATES


def rows(nnsight, replay):
    output = []
    for template in range(TEMPLATES):
        for _ in range(GROUPS_PER_TEMPLATE):
            output.append({
                "template": str(template), "same_selected_mask": False, "audit_seconds": 1.0,
                "arms": [{"fidelity": agreement, "accuracy": .8, "count": count, "seconds": 80, "full_accuracy": .9}
                         for agreement, count in ((nnsight, 128), (replay, 256))],
            })
    return output


def test_more_candidates_alone_cannot_pass():
    result = summarize(rows(.8, .8))
    assert result["candidate_count_ratio"] == 2
    assert result["replay_minus_nnsight_agreement"] == 0
    assert not result["higher_fidelity_established"]


def test_template_bootstrap_distinguishes_superiority_and_uncertainty():
    positive = rows(.75, 1)
    assert summarize(positive)["higher_fidelity_established"]
    mixed = deepcopy(positive)
    for row in mixed[:8]:
        row["arms"][1]["fidelity"] = .5
    report = summarize(mixed)
    assert report["replay_minus_nnsight_agreement"] > 0
    assert report["one_sided_lower_95"] <= 0
    assert not report["higher_fidelity_established"]
