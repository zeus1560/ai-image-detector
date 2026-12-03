"""Gradio 데모의 torch 없는 순수 함수 (SPEC-06).

판정 영역 계산, 표시용 축소, 히트맵 합성, 판정·에러 문구, 한계 문구.
torch·gradio를 import하지 않는다 (로컬 pytest, 완료 기준 A).
크롭 좌표는 평가와 같은 규칙이어야 하므로 transforms·cam_overlay의 함수를 그대로 쓴다 (새로 쓰지 않음).
"""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw

from src.model import cam_overlay
from src.model.transforms import CropSizeError  # noqa: F401  (app.py·테스트가 이 이름으로 잡는다)

CROP_SIZE = 256  # 평가 크롭 (SPEC-02 1절). 두 모델의 config.json crop_size와 같아야 한다
DISPLAY_MAX = 1024  # 판정 영역 그림의 표시용 긴 변 최대 (처리 방식 3)
OVERLAY_ALPHA = 0.5  # SPEC-05와 같은 투명도
CMAP = "jet"  # SPEC-05와 같은 색 지도
HEATMAP_ZOOM = 2  # 히트맵 표시용 nearest 확대 배율 (256 → 512)
BOX_COLOR = (255, 0, 0)
BOX_WIDTH = 3

DECISION_FAKE = "AI 생성"
DECISION_REAL = "실제"


# ---------------------------------------------------------------- 판정 영역


def judgement_box(width: int, height: int) -> tuple[int, int, int, int]:
    """모델이 보는 영역 (x, y, 너비, 높이). 한 변이라도 256 미만이면 CropSizeError를 그대로 올린다."""
    return cam_overlay.crop_box(width, height, CROP_SIZE)


def crop_error_message(width: int, height: int) -> str:
    return f"사진이 {CROP_SIZE}×{CROP_SIZE}보다 작아 판정할 수 없습니다 ({width}×{height})"


def open_error_message() -> str:
    return (
        "이미지로 열 수 없는 파일입니다. JPEG·PNG 같은 일반 이미지 파일을 올려 주세요. "
        "HEIC 등 일부 형식과 깨진 파일은 열 수 없습니다."
    )


def box_markdown(width: int, height: int, box) -> str:
    x, y, bw, bh = box
    return (
        f"모델은 사각형 안(중앙 {CROP_SIZE}×{CROP_SIZE})만 봅니다. "
        f"원본 {width}×{height} 중 판정 영역 ({x}, {y})~({x + bw}, {y + bh})"
    )


# ---------------------------------------------------------------- 표시용 축소


def display_scale(width: int, height: int) -> tuple[float, tuple[int, int]]:
    """긴 변이 DISPLAY_MAX를 넘으면 그 이하로 줄일 비율과 새 크기. 아니면 (1.0, 원래 크기)."""
    long_side = max(width, height)
    if long_side <= DISPLAY_MAX:
        return 1.0, (width, height)
    scale = DISPLAY_MAX / long_side
    new_w = min(DISPLAY_MAX, max(1, round(width * scale)))
    new_h = min(DISPLAY_MAX, max(1, round(height * scale)))
    return scale, (new_w, new_h)


def scale_box(box, scale: float) -> tuple[int, int, int, int]:
    """사각형 (x, y, 너비, 높이)를 표시 비율에 맞춘다. 비율 1이면 그대로."""
    if scale == 1.0:
        return tuple(int(v) for v in box)
    return tuple(int(round(v * scale)) for v in box)


def box_preview(image_rgb: Image.Image, box) -> Image.Image:
    """표시용으로만 줄인 원본 위에 판정 영역 사각형을 그린다 (모델 입력과 무관, 그림 안에 글자 없음)."""
    scale, size = display_scale(image_rgb.width, image_rgb.height)
    preview = image_rgb.resize(size, Image.Resampling.LANCZOS) if scale != 1.0 else image_rgb.copy()
    x, y, bw, bh = scale_box(box, scale)
    ImageDraw.Draw(preview).rectangle((x, y, x + bw - 1, y + bh - 1), outline=BOX_COLOR, width=BOX_WIDTH)
    return preview


# ---------------------------------------------------------------- 히트맵


def heatmap_overlay(crop_rgb: Image.Image, cam) -> tuple[Image.Image | None, float]:
    """판정 영역(256×256) 위에 히트맵을 겹친 그림과 원시 cam_max.

    이미지별 척도(normalize_per_image) → 256×256 nearest 확대(upsample_nearest) → jet 색 →
    crop 위에 alpha 0.5로 합성 → 표시용 2배 nearest 확대. cam_max <= 0이면 그림 대신 None ("근거 없음" 표시 경로).
    """
    from matplotlib import colormaps  # 이 함수에서만 필요 (모듈 import 시 matplotlib을 요구하지 않음)

    norm, cam_max = cam_overlay.normalize_per_image(cam)
    if cam_max <= 0:
        return None, cam_max
    if crop_rgb.size != (CROP_SIZE, CROP_SIZE):
        raise ValueError(f"판정 영역 크기가 {CROP_SIZE}×{CROP_SIZE}가 아닙니다: {crop_rgb.size}")
    up = cam_overlay.upsample_nearest(norm, CROP_SIZE, CROP_SIZE)
    colors = colormaps[CMAP](up)[..., :3]  # 0~1 RGB
    base = np.asarray(crop_rgb.convert("RGB"), dtype=np.float64) / 255.0
    blended = (1.0 - OVERLAY_ALPHA) * base + OVERLAY_ALPHA * colors
    out = Image.fromarray(np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    zoomed = out.resize((CROP_SIZE * HEATMAP_ZOOM, CROP_SIZE * HEATMAP_ZOOM), Image.Resampling.NEAREST)
    return zoomed, cam_max


# ---------------------------------------------------------------- 판정 문구


def sigmoid(logit: float) -> float:
    """가짜 확률. 큰 |logit|에서 exp 오버플로가 나지 않게 부호에 따라 식을 나눈다."""
    logit = float(logit)
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)


def decision_text(logit: float) -> str:
    """로짓 >= 0이면 "AI 생성" (임계값 0.5 = 로짓 0, gradcam.py의 pred와 같은 규칙)."""
    return DECISION_FAKE if float(logit) >= 0 else DECISION_REAL


def model_markdown(name: str, logit: float, cam_max: float) -> str:
    lines = [
        f"### {name}",
        f"- 가짜 확률: **{sigmoid(logit):.3f}**",
        f"- 판정: **{decision_text(logit)}** (임계값 0.5)",
        f"- 원시 cam_max: {cam_max:.4g}",
    ]
    if cam_max <= 0:
        lines.append("- 가짜 쪽 근거 없음 (cam_max = 0)")
    return "\n".join(lines)


# ---------------------------------------------------------------- 여러 장 업로드 (확정 후 보완 2)

MAX_FILES = 12
NOTICE_LINE = "참고용 판정입니다. 검증 범위와 한계는 아래 '자세히'를 참고하세요."
LIMITS_TITLE = "자세히 (검증 범위와 한계)"
SUMMARY_COLUMNS = [
    "순서", "파일", "크기",
    "베이스라인 가짜 확률", "베이스라인 판정",
    "증강 가짜 확률", "증강 판정",
    "안내",
]


def order_files(paths) -> list:
    """파일 이름(basename) 순으로 정렬한다. 이름이 같으면 전체 경로로 순서를 고정한다."""
    return sorted(paths, key=lambda p: (os.path.basename(str(p)), str(p)))


def too_many_message(n: int) -> str:
    return f"한 번에 최대 {MAX_FILES}장까지 올릴 수 있습니다 (올린 파일 {n}장). {MAX_FILES}장 이하로 다시 올려 주세요."


def summary_row(order: int, name: str, size=None, logits=None, error=None) -> list:
    """요약 표 한 줄 (SUMMARY_COLUMNS 순서).

    logits: (베이스라인 로짓, 증강 로짓). error가 있으면 확률·판정 칸은 비우고 안내 칸에 error 문구.
    size: (W, H) 또는 None (열기 실패).
    """
    size_text = f"{size[0]}×{size[1]}" if size is not None else ""
    if error is not None:
        return [order, name, size_text, "", "", "", "", error]
    base, aug = logits
    return [
        order, name, size_text,
        f"{sigmoid(base):.3f}", decision_text(base),
        f"{sigmoid(aug):.3f}", decision_text(aug),
        "",
    ]


def escape_markdown_tilde(text: str) -> str:
    """Gradio 마크다운이 한 줄 안의 ~ 두 개를 취소선으로 읽지 않게 ~를 \\~로 바꾼다 (표시할 때만)."""
    return text.replace("~", "\\~")


# ---------------------------------------------------------------- 한계 문구 (SPEC-06 처리 방식 4절, 이 상수 한 곳에서만 정의)

LIMITS_MARKDOWN = """\
### 이 데모의 한계
- 판정 영역: 사진 중앙 256×256만 본다. 큰 사진은 나머지 부분을 보지 않는다.
- 판정 기준 0.5는 test 결과를 보고 바꾸지 않았다.
- JPEG 압축본(품질 90·75·50·30, SD v1.4 test, 실제 725 + 가짜 728장): 정확도 기존 모델 51.2~91.6%, 압축 증강 모델 94.6~98.1%. 품질 30에서 기존 51.20%, 증강 94.63%.
- 단, 압축되지 않은 원본(SD v1.4 test, 컬러 실제 725장)에서 실제 사진 오탐률은 증강 모델 2.76% (20/725), 기존 모델 0.97% (7/725). 증강 모델이 실제 사진을 더 자주 AI로 판정한다.
- 실제 카톡 전송본(카톡 '일반' 화질, 512×512 유지, 실제 100 + 가짜 100장): 두 모델 모두 정확도 98.5% (197/200). 장수가 적어 두 모델의 차이는 말할 수 없다.
- 확인한 카톡 조건은 '일반' 화질·512 하나뿐이다. 휴대폰으로 찍은 큰 사진을 카톡으로 보내는 경우(리사이즈), 다른 화질 설정은 (미확인).
- 흑백·저채도 사진: 근거 부족. test 흑백 실제 25장에서 오탐률 베이스라인 8% (2/25), 증강 16% (4/25). 학습에 흑백 실제 사진이 없었다.
- 학습에 없던 생성기: Wukong 미탐률 베이스라인 3.29% (24/729), 증강 3.57% (26/729). 최신 생성 모델은 (미확인).
- 학습 데이터는 GenImage(ImageNet 실제 사진 + SD v1.4, 512×512 JPEG Q96)뿐이다. 휴대폰 사진, 스크린샷 등 다른 출처 사진에서의 성능은 (미확인).
- 큰 사진의 스케일: 학습 사진은 512×512 기준본(리사이즈 없음)에서 256을 잘라 썼다. 휴대폰 원본처럼 큰 사진에서는 중앙 256이 장면의 훨씬 작은 부분이라, 같은 256이라도 학습 때와 담긴 내용의 크기(스케일)가 다르다. 이런 사진에서의 성능은 (미확인).
- 히트맵은 "모델이 가짜 쪽 근거를 어디서 찾았나"의 근사이며 판단 이유의 증명이 아니다. 이미지별 척도라 색이 진해도 근거가 강하다는 뜻이 아니다 (원시 cam_max를 함께 볼 것).
- 이 데모의 판정은 참고용이며 실험 결과가 아니다.
"""
