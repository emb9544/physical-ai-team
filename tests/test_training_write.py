"""scripts/training_write.py --report: skipped links grouped by dataset, with the models that want it."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "training_write.py"
spec = importlib.util.spec_from_file_location("training_write", SCRIPT)
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)


def test_report_groups_skipped_links_by_dataset():
    skipped = [
        {"paper": "2503.14734", "model": "GR00T N1", "dataset": "DROID", "dataset_key": "droid", "page": 9},
        {"paper": "2410.07864", "model": "RDT-1B", "dataset": "DROID", "dataset_key": "droid", "page": 20},
        {"paper": "2505.06111", "model": "UniVLA", "dataset": "Ego4D", "dataset_key": "ego4d", "page": 6},
        {"paper": "2503.14734", "model": "GR00T N1", "dataset": "Ego4D", "dataset_key": "ego4d", "page": 11},
        {"paper": "2505.06111", "model": "UniVLA", "dataset": "Ego4D", "dataset_key": "ego4d", "page": 9},
    ]
    out = W.report(skipped)
    assert out.splitlines() == [
        "5 link(s) skipped for want of a dataset row, 2 dataset(s):",
        "  DROID  [droid]",
        "    GR00T N1 (2503.14734, p9)",
        "    RDT-1B (2410.07864, p20)",
        "  Ego4D  [ego4d]",
        "    GR00T N1 (2503.14734, p11)",
        "    UniVLA (2505.06111, p6, p9)",
    ]
    assert W.report([]) == "no trained_on link was skipped for want of a dataset row"
