import pandas as pd

from divergence_meter.data.prepare import assign_group_stratified_splits


def test_groups_never_cross_splits():
    rows = []
    for group_index in range(60):
        label = "scam" if group_index % 2 else "legit"
        for _ in range(1 + group_index % 3):
            rows.append({"group_id": f"g{group_index}", "label": label})
    frame = pd.DataFrame(rows)
    splits = assign_group_stratified_splits(frame, seed=2026)
    checked = frame.assign(split=splits).groupby("group_id")["split"].nunique()
    assert checked.max() == 1
    assert set(splits) == {"train", "validation", "test"}
