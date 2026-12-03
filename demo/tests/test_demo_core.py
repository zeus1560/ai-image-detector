"""SPEC-06 완료 기준 A (로컬 pytest, torch 없이). 실행: 레포 루트에서 python -m pytest demo/tests -q"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from demo import demo_core as dc
from src.model import cam_overlay, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = REPO_ROOT / "docs" / "spec" / "SPEC-06-gradio-demo.md"


# A1. 판정 영역
def test_judgement_box_matches_eval_crop():
    assert dc.judgement_box(512, 512) == (128, 128, 256, 256)
    assert dc.judgement_box(300, 260) == (16, 0, 256, 256)
    x, y = transforms.eval_crop_origin(4032, 3024, 256)
    assert dc.judgement_box(4032, 3024) == (x, y, 256, 256)


def test_judgement_box_is_eval_crop_region():
    # 그려지는 사각형 안의 픽셀이 모델 입력(eval_crop)과 같다
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (300, 410, 3), dtype=np.uint8), mode="RGB")
    x, y, w, h = dc.judgement_box(image.width, image.height)
    expected = np.asarray(transforms.eval_crop(image, dc.CROP_SIZE))
    assert np.array_equal(np.asarray(image)[y : y + h, x : x + w], expected)


# A2. 256 미만
def test_small_image_crop_error_message():
    with pytest.raises(transforms.CropSizeError):
        dc.judgement_box(200, 512)
    message = dc.crop_error_message(200, 512)
    assert "200×512" in message
    assert message == "사진이 256×256보다 작아 판정할 수 없습니다 (200×512)"


# A3. 표시용 축소
def test_display_scale_large_image():
    scale, (w, h) = dc.display_scale(4032, 3024)
    assert max(w, h) <= dc.DISPLAY_MAX
    assert (w, h) == (1024, 768)
    box = dc.judgement_box(4032, 3024)
    scaled = dc.scale_box(box, scale)
    assert scaled == tuple(round(v * scale) for v in box)
    assert scaled[2] == scaled[3] == 65  # 256 × 1024/4032 = 65.0…


def test_display_scale_portrait_and_odd_sizes():
    for width, height in [(3024, 4032), (2001, 1999), (1025, 300), (5000, 257)]:
        scale, (w, h) = dc.display_scale(width, height)
        assert scale < 1
        assert max(w, h) <= dc.DISPLAY_MAX


def test_display_scale_small_image_unchanged():
    for width, height in [(512, 512), (1024, 1024), (1024, 300)]:
        scale, size = dc.display_scale(width, height)
        assert scale == 1.0 and size == (width, height)
        box = dc.judgement_box(width, height)
        assert dc.scale_box(box, scale) == box


def test_box_preview_size():
    image = Image.new("RGB", (2048, 1536), (10, 20, 30))
    preview = dc.box_preview(image, dc.judgement_box(2048, 1536))
    assert preview.size == (1024, 768)
    small = Image.new("RGB", (512, 512), (10, 20, 30))
    assert dc.box_preview(small, dc.judgement_box(512, 512)).size == (512, 512)
    assert small.getpixel((128, 128)) == (10, 20, 30)  # 원본은 바뀌지 않는다


# A4. 히트맵 합성
def _expected_overlay(crop, cam):
    from matplotlib import colormaps

    norm, _ = cam_overlay.normalize_per_image(cam)
    up = cam_overlay.upsample_nearest(norm, 256, 256)
    blended = 0.5 * np.asarray(crop, dtype=np.float64) / 255.0 + 0.5 * colormaps["jet"](up)[..., :3]
    return np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)


def test_heatmap_overlay_uses_upsample_nearest():
    cam = np.zeros((8, 8))
    cam[0, 0] = 2.0
    cam[7, 7] = 1.0
    cam[3, 5] = 0.5
    rng = np.random.default_rng(1)
    crop = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), mode="RGB")
    image, cam_max = dc.heatmap_overlay(crop, cam)
    assert cam_max == 2.0
    assert image.size == (512, 512)
    out = np.asarray(image)
    # 2배 nearest 확대: 2×2 블록이 모두 같다
    assert np.array_equal(out[0::2, 0::2], out[1::2, 1::2])
    assert np.array_equal(out[0::2, 0::2], _expected_overlay(crop, cam))


def test_heatmap_overlay_block_structure():
    # 크롭이 단색이면 결과는 8×8 지도의 32×32(표시 64×64) 블록 구조를 그대로 가진다
    cam = np.arange(64, dtype=np.float64).reshape(8, 8)
    crop = Image.new("RGB", (256, 256), (128, 128, 128))
    image, _ = dc.heatmap_overlay(crop, cam)
    out = np.asarray(image)
    for i in range(8):
        for j in range(8):
            block = out[i * 64 : (i + 1) * 64, j * 64 : (j + 1) * 64]
            assert (block == block[0, 0]).all()


def test_heatmap_overlay_no_evidence():
    crop = Image.new("RGB", (256, 256), (0, 0, 0))
    image, cam_max = dc.heatmap_overlay(crop, np.zeros((8, 8)))
    assert image is None and cam_max == 0.0
    text = dc.model_markdown("베이스라인", -1.0, cam_max)
    assert "가짜 쪽 근거 없음 (cam_max = 0)" in text
    assert "가짜 쪽 근거 없음" not in dc.model_markdown("베이스라인", 1.0, 0.3)


# A5. 판정 문구
def test_decision_text():
    assert dc.decision_text(0.0) == "AI 생성"
    assert dc.decision_text(-0.01) == "실제"
    assert dc.decision_text(3.0) == "AI 생성"


def test_sigmoid_stable():
    assert dc.sigmoid(0.0) == 0.5
    assert dc.sigmoid(1000.0) == 1.0
    assert dc.sigmoid(-1000.0) == 0.0
    assert abs(dc.sigmoid(2.0) + dc.sigmoid(-2.0) - 1.0) < 1e-12


def test_model_markdown_contents():
    text = dc.model_markdown("증강", 0.0, 1.23456)
    assert "### 증강" in text
    assert "0.500" in text
    assert "AI 생성" in text
    assert "1.235" in text


def test_box_markdown():
    text = dc.box_markdown(512, 512, (128, 128, 256, 256))
    assert text == "모델은 사각형 안(중앙 256×256)만 봅니다. 원본 512×512 중 판정 영역 (128, 128)~(384, 384)"


# 보완 2 A. 요약 표, 파일 이름순, 장수 제한
def test_summary_row_normal():
    row = dc.summary_row(1, "1_fake_original.jpg", (512, 512), logits=(0.0, -2.0))
    assert len(row) == len(dc.SUMMARY_COLUMNS)
    assert row == [1, "1_fake_original.jpg", "512×512", "0.500", "AI 생성", f"{dc.sigmoid(-2.0):.3f}", "실제", ""]


def test_summary_row_small_image():
    message = dc.crop_error_message(200, 512)
    row = dc.summary_row(2, "small.png", (200, 512), error=message)
    assert row == [2, "small.png", "200×512", "", "", "", "", message]


def test_summary_row_open_failure():
    message = dc.open_error_message()
    row = dc.summary_row(3, "photo.heic", None, error=message)
    assert row == [3, "photo.heic", "", "", "", "", "", message]


def test_order_files_by_name():
    names = ["1_fake_original.jpg", "2_fake_jpeg30.jpg", "3_fake_kakao.jpg",
             "4_real_original.jpg", "5_real_jpeg30.jpg", "6_real_kakao.jpg"]
    # Gradio 임시 폴더처럼 파일마다 다른 상위 폴더, 섞인 순서
    dirs = ["/tmp/gradio/f3", "/tmp/gradio/a1", "/tmp/gradio/zz", "/tmp/gradio/00", "/tmp/gradio/b7", "/tmp/gradio/c2"]
    paths = [f"{d}/{n}" for d, n in zip(dirs, names)]
    shuffled = [paths[i] for i in (4, 0, 5, 2, 3, 1)]
    ordered = dc.order_files(shuffled)
    assert [p.rsplit("/", 1)[1] for p in ordered] == names


def test_too_many_message():
    assert dc.MAX_FILES == 12
    message = dc.too_many_message(13)
    assert "12" in message and "13" in message


def test_escape_markdown_tilde():
    escaped = dc.escape_markdown_tilde(dc.LIMITS_MARKDOWN)
    assert "51.2\\~91.6%" in escaped and "94.6\\~98.1%" in escaped
    assert "~" not in escaped.replace("\\~", "")
    assert escaped.replace("\\~", "~") == dc.LIMITS_MARKDOWN


# A6. 한계 문구
LIMIT_NUMBERS = [
    "51.2~91.6%",
    "94.6~98.1%",
    "51.20%",
    "94.63%",
    "2.76% (20/725)",
    "0.97% (7/725)",
    "98.5% (197/200)",
    "8% (2/25)",
    "16% (4/25)",
    "3.29% (24/729)",
    "3.57% (26/729)",
]


def test_limits_numbers():
    for number in LIMIT_NUMBERS:
        assert number in dc.LIMITS_MARKDOWN, number


def test_limits_match_spec_section_4():
    # 스펙 4절의 항목을 글자 그대로 담는다 (수치를 바꾸거나 반올림하지 않음)
    text = SPEC_PATH.read_text(encoding="utf-8")
    section = text.split("### 4. 화면에 넣는 한계 문구", 1)[1].split("\n### ", 1)[0]
    bullets = [line for line in section.splitlines() if line.startswith("- ")]
    assert len(bullets) == 12
    limit_bullets = [line for line in dc.LIMITS_MARKDOWN.splitlines() if line.startswith("- ")]
    assert limit_bullets == bullets  # 항목과 순서가 4절과 같다
