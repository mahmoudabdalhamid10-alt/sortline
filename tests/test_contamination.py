import numpy as np
import pytest

from sortline import BIN_PROFILES, MATERIALS
from sortline.contamination import contamination_rate, contamination_report, item_evidence


def one_hot(material):
    v = np.zeros(len(MATERIALS))
    v[MATERIALS.index(material)] = 1.0
    return v


def test_clean_load_is_zero():
    probs = [one_hot("Plastic"), one_hot("Cardboard"), one_hot("Glass")]
    assert contamination_rate(probs, "recycling_mixed") == pytest.approx(0.0)


def test_fully_contaminated_load_is_one():
    probs = [one_hot("Food Organics"), one_hot("Vegetation")]
    assert contamination_rate(probs, "recycling_mixed") == pytest.approx(1.0)


def test_uniform_distribution_uses_expected_share():
    probs = [np.full(len(MATERIALS), 1 / len(MATERIALS))] * 2
    rejected = len(MATERIALS) - len(BIN_PROFILES["recycling_mixed"]["accept"])
    assert contamination_rate(probs, "recycling_mixed") == pytest.approx(rejected / len(MATERIALS))


def test_landfill_accepts_everything():
    probs = [one_hot(m) for m in MATERIALS]
    assert contamination_rate(probs, "landfill") == pytest.approx(0.0)


def test_weights_change_the_rate():
    probs = [one_hot("Plastic"), one_hot("Food Organics")]
    assert contamination_rate(probs, "recycling_mixed", weights=[9, 1]) == pytest.approx(0.1)
    assert contamination_rate(probs, "recycling_mixed", weights=[1, 9]) == pytest.approx(0.9)


def test_item_evidence_tracks_uncertainty():
    probs = [[0.5, 0.5, 0, 0, 0, 0, 0, 0, 0]]  # Cardboard vs Food Organics
    assert item_evidence(probs, "recycling_mixed")[0] == pytest.approx(0.5)


def test_report_names_drivers_and_flags_items():
    probs = [one_hot("Plastic"), one_hot("Food Organics"), one_hot("Textile Trash")]
    report = contamination_report(probs, "recycling_mixed")
    assert report["items"] == 3
    assert report["contamination_rate"] == pytest.approx(2 / 3)
    assert {d["material"] for d in report["drivers"]} == {"Food Organics", "Textile Trash"}
    assert len(report["flagged_items"]) == 2


def test_bad_shapes_and_sums_raise():
    with pytest.raises(ValueError):
        contamination_rate([[0.5, 0.5]], "recycling_mixed")
    with pytest.raises(ValueError):
        contamination_rate([np.full(len(MATERIALS), 0.5)], "recycling_mixed")
    with pytest.raises(KeyError):
        contamination_rate([one_hot("Plastic")], "not_a_profile")
    with pytest.raises(ValueError):
        contamination_rate([one_hot("Plastic")], "recycling_mixed", weights=[1, 2])
