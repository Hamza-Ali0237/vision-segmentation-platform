from src.data.splits import PARTS, load_splits, make_splits, save_splits
from tests.synthetic import write_dataset


def test_splits_do_not_overlap(tmp_path):
    images, masks, metadata = write_dataset(tmp_path, n=100)
    splits = make_splits(images, masks, metadata, seed=42)
    train, val, test = (set(splits[p]) for p in PARTS)
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 100
    assert (len(train), len(val), len(test)) == (80, 10, 10)


def test_every_split_has_both_sources_and_labels(tmp_path):
    images, masks, metadata = write_dataset(tmp_path, n=100)
    splits = make_splits(images, masks, metadata, seed=42)
    for part in PARTS:
        ids = [int(name.split(".")[0]) for name in splits[part]]
        assert {i % 4 == 0 for i in ids} == {True, False}
        assert {i % 2 for i in ids} == {0, 1}


def test_same_seed_gives_same_file(tmp_path):
    images, masks, metadata = write_dataset(tmp_path / "data", n=50)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_splits(make_splits(images, masks, metadata, seed=7), first)
    save_splits(make_splits(images, masks, metadata, seed=7), second)
    assert first.read_bytes() == second.read_bytes()
    assert load_splits(first)["seed"] == 7
