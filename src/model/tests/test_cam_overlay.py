"""SPEC-05 A: cam_overlay.py 테스트 (배치, 정규화, 모델 비교 입력 검사)."""

import numpy as np
import pytest

from src.model.cam_overlay import (
    SelectionMismatchError,
    check_same_selection,
    normalize_per_image,
    normalize_shared,
    place_on_image,
    upsample_nearest,
)


def one_hot(h, w, i, j):
    cam = np.zeros((h, w))
    cam[i, j] = 1.0
    return cam


def ones_at(canvas):
    ys, xs = np.nonzero(canvas)
    return (ys.min(), ys.max()), (xs.min(), xs.max()), len(ys)


def test_place_8x8_on_512():
    canvas, box = place_on_image(one_hot(8, 8, 0, 0), 512, 512, 256)
    assert box == (128, 128, 256, 256)
    assert ones_at(canvas) == ((128, 159), (128, 159), 32 * 32)
    assert canvas[128:160, 128:160].min() == 1.0

    canvas, _ = place_on_image(one_hot(8, 8, 7, 7), 512, 512, 256)
    assert ones_at(canvas) == ((352, 383), (352, 383), 32 * 32)


def test_place_row_col_orientation():
    """(i, j) 칸은 y = i 블록, x = j 블록에 놓인다."""
    canvas, _ = place_on_image(one_hot(8, 8, 0, 7), 512, 512, 256)
    assert ones_at(canvas) == ((128, 159), (352, 383), 32 * 32)


def test_place_crop_none_and_1x1():
    canvas, box = place_on_image(np.array([[0.7]]), 32, 32, None)
    assert box == (0, 0, 32, 32)
    assert canvas.shape == (32, 32)
    assert np.all(canvas == 0.7)

    canvas, _ = place_on_image(one_hot(2, 2, 1, 0), 32, 32, None)
    assert ones_at(canvas) == ((16, 31), (0, 15), 16 * 16)


def test_upsample_rejects_non_multiple():
    with pytest.raises(ValueError):
        upsample_nearest(np.ones((3, 3)), 256, 256)


def test_normalize_per_image():
    cam = np.array([[0.0, 2.0], [1.0, 4.0]])
    norm, peak = normalize_per_image(cam)
    assert peak == 4.0
    np.testing.assert_array_equal(norm, [[0.0, 0.5], [0.25, 1.0]])


def test_normalize_shared_keeps_ratio():
    a = np.array([[0.0, 2.0]])
    b = np.array([[1.0, 0.5]])
    (na, nb), peak = normalize_shared([a, b])
    assert peak == 2.0
    np.testing.assert_array_equal(na, [[0.0, 1.0]])
    np.testing.assert_array_equal(nb, [[0.5, 0.25]])
    assert nb.max() / na.max() == b.max() / a.max()  # 원시값 비율 유지


def test_normalize_zero_max():
    norm, peak = normalize_per_image(np.zeros((8, 8)))
    assert peak == 0.0 and np.all(norm == 0)
    norms, peak = normalize_shared([np.zeros((2, 2)), np.zeros((2, 2))])
    assert peak == 0.0 and all(np.all(n == 0) for n in norms)


def test_check_same_selection(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("set,group\nP,o1\n", encoding="utf-8")
    b.write_text("set,group\nP,o1\n", encoding="utf-8")
    assert len(check_same_selection(a, b)) == 64
    b.write_text("set,group\nP,o2\n", encoding="utf-8")
    with pytest.raises(SelectionMismatchError):
        check_same_selection(a, b)
