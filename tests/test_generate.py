import pytest

from sheldon.data import SHELDON_SET, read_records, riddle_from_dict
from sheldon.generate import generate, is_held_out
from sheldon.kr import solve

SIZES = {"train": 2000, "val": 200, "test_iid": 200, "test_combo": 100, "test_long": 100}


@pytest.fixture(scope="module")
def splits():
    return generate(seed=1, sizes=SIZES)


def test_sizes(splits):
    assert {k: len(v) for k, v in splits.items()} == SIZES


def test_deterministic_for_a_seed(splits):
    assert generate(seed=1, sizes=SIZES) == splits


def test_problems_never_shared_across_splits(splits):
    keys = {s: {riddle_from_dict(r) for r in records} for s, records in splits.items()}
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not keys[a] & keys[b], f"{a} and {b} share problems"


def test_batman_plus_man_bat_only_in_test_combo(splits):
    for split, records in splits.items():
        held = [is_held_out(riddle_from_dict(r)) for r in records]
        assert all(held) if split == "test_combo" else not any(held)


def test_sheldon_set_never_generated(splits):
    sheldon = {riddle_from_dict(r) for r in read_records(SHELDON_SET)}
    for records in splits.values():
        assert not sheldon & {riddle_from_dict(r) for r in records}


def test_depths(splits):
    assert {r["depth"] for r in splits["train"]} == {1, 2}
    assert {r["depth"] for r in splits["test_long"]} == {3}


def test_labels_come_from_the_reasoner(splits):
    for records in splits.values():
        for r in records:
            assert r["target"] == solve(riddle_from_dict(r)).answer


def test_extended_training_set_never_touches_the_test_splits(tmp_path, splits):
    from sheldon.generate import extend_train, save

    save(splits, tmp_path)
    bigger = extend_train(tmp_path, 500, seed=9)
    assert len(bigger) == SIZES["train"] + 500
    held = {riddle_from_dict(r) for s in ("val", "test_iid", "test_combo", "test_long") for r in splits[s]}
    assert not held & {riddle_from_dict(r) for r in bigger}
    assert len({riddle_from_dict(r) for r in bigger}) == len(bigger)
