"""Grad-CAM 지도 업샘플, 원본 좌표 배치, 정규화, 모델 비교 입력 검사 (SPEC-05 처리 방식 4·5).

torch를 import하지 않는다 (numpy 배열로 로컬 pytest 확인).
크롭 상자 좌표는 평가 입력과 같은 규칙이어야 하므로 transforms.eval_crop_origin을 그대로 쓴다
(transforms.py도 torch를 import하지 않는다).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .transforms import eval_crop_origin


class SelectionMismatchError(ValueError):
    """두 Grad-CAM 실행의 selection.csv가 달라 같은 사진을 비교한다고 보장할 수 없을 때."""


def upsample_nearest(cam: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """h × w 지도의 각 칸을 같은 크기 블록으로 늘린다 (nearest, 처리 방식 4).

    out_h, out_w가 h, w의 배수가 아니면 ValueError (칸 크기가 달라지는 것을 막기 위함).
    """
    cam = np.asarray(cam, dtype=np.float64)
    if cam.ndim != 2:
        raise ValueError(f"지도는 2차원이어야 합니다: {cam.shape}")
    h, w = cam.shape
    if out_h % h or out_w % w:
        raise ValueError(f"출력 크기 {out_h}×{out_w}가 지도 크기 {h}×{w}의 배수가 아닙니다")
    return np.repeat(np.repeat(cam, out_h // h, axis=0), out_w // w, axis=1)


def crop_box(width: int, height: int, crop_size) -> tuple[int, int, int, int]:
    """모델이 본 영역 (x, y, 너비, 높이). crop_size가 None이면 이미지 전체."""
    if crop_size is None:
        return 0, 0, width, height
    x, y = eval_crop_origin(width, height, crop_size)
    return x, y, crop_size, crop_size


def place_on_image(cam: np.ndarray, width: int, height: int, crop_size):
    """지도를 업샘플해 원본 이미지(height × width) 좌표의 평가 크롭 상자에 놓는다.

    상자 밖은 0이다 (모델이 보지 않은 영역). 반환: (canvas, box). box = (x, y, 너비, 높이)
    """
    x, y, bw, bh = crop_box(width, height, crop_size)
    canvas = np.zeros((height, width), dtype=np.float64)
    canvas[y : y + bh, x : x + bw] = upsample_nearest(cam, bh, bw)
    return canvas, (x, y, bw, bh)


def normalize_per_image(cam: np.ndarray) -> tuple[np.ndarray, float]:
    """이미지별 척도: 자기 최대값으로 나눈다. 최대값이 0이면 전부 0. 반환: (정규화 지도, 원시 최대값)."""
    cam = np.asarray(cam, dtype=np.float64)
    peak = float(cam.max()) if cam.size else 0.0
    if peak <= 0:
        return np.zeros_like(cam), peak
    return cam / peak, peak


def normalize_shared(cams) -> tuple[list[np.ndarray], float]:
    """줄 공통 척도: 여러 지도의 최대값 하나로 모두 나눈다 (원시값 비율 유지).

    최대값이 0이면 모두 0. 반환: (정규화 지도 목록, 공통 최대값).
    """
    cams = [np.asarray(c, dtype=np.float64) for c in cams]
    peak = max((float(c.max()) for c in cams if c.size), default=0.0)
    if peak <= 0:
        return [np.zeros_like(c) for c in cams], peak
    return [c / peak for c in cams], peak


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_same_selection(path_a, path_b) -> str:
    """두 실행의 selection.csv sha256이 같아야 한다 (처리 방식 5). 다르면 SelectionMismatchError. 반환: sha256."""
    sha_a, sha_b = file_sha256(Path(path_a)), file_sha256(Path(path_b))
    if sha_a != sha_b:
        raise SelectionMismatchError(
            "두 실행의 selection.csv가 다릅니다 (같은 사진 비교를 보장할 수 없음)\n"
            f"  {path_a}: {sha_a}\n  {path_b}: {sha_b}"
        )
    return sha_a
