import pytest

from compare_models import compare


def write_csv(path, scores):
    lines = ["filename,dice,iou"] + [f"{name},{d},{d - 0.05}" for name, d in scores.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_paired_difference(tmp_path):
    a = write_csv(tmp_path / "a.csv", {"1.png": 0.80, "2.png": 0.90, "3.png": 0.70})
    # same images in another order, each 0.02 better
    b = write_csv(tmp_path / "b.csv", {"3.png": 0.72, "1.png": 0.82, "2.png": 0.92})

    result = compare(a, b, n_resamples=200)

    assert result["n_images"] == 3
    assert result["dice_b_higher"] == 3
    assert result["dice_diff_mean"] == pytest.approx(0.02)
    assert result["dice_diff_ci95"] == pytest.approx([0.02, 0.02])
    assert result["iou_diff_mean"] == pytest.approx(0.02)


def test_different_images_rejected(tmp_path):
    a = write_csv(tmp_path / "a.csv", {"1.png": 0.8})
    b = write_csv(tmp_path / "b.csv", {"2.png": 0.8})
    with pytest.raises(ValueError):
        compare(a, b)
