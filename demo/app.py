"""Gradio 데모 최소판 (SPEC-06).

실행 (레포 루트에서, Colab):
  python -u -m demo.app --baseline-run-dir <run_dir> --aug-run-dir <run_dir> \
      --baseline-sha256 <sha256> --aug-sha256 <sha256> [--expected-epoch 17] [--share]

torch·gradio가 필요해 Colab에서만 실행한다. torch 없는 로직은 demo_core.py에 있고 로컬 pytest로 확인한다.
노트북에서 load_models·analyze를 직접 불러 쓸 수 있게 Gradio 화면과 분리한다 (완료 기준 B3).
업로드 이미지와 결과 그림은 저장하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

from src.model import cam_overlay, train, transforms
from src.model.gradcam import GradCAM

from . import demo_core as dc

EXPECTED_MODEL = "resnet50"
TO_TENSOR = T.Compose([T.ToTensor(), T.Normalize(train.IMAGENET_MEAN, train.IMAGENET_STD)])
MODEL_KEYS = ("baseline", "aug")
MODEL_NAMES = {"baseline": "베이스라인", "aug": "증강"}


class DemoSetupError(RuntimeError):
    """체크포인트·학습 설정이 기대값과 달라 시연을 시작하면 안 될 때."""


# ---------------------------------------------------------------- 시작 (처리 방식 1)


def _load_one(key: str, run_dir, expected_sha256: str, expected_epoch: int, device) -> dict:
    run_dir = Path(run_dir)
    ckpt_path = run_dir / "best.pt"
    # 1. sha256 (다른 가중치로 시연하는 것을 막음)
    sha256 = cam_overlay.file_sha256(ckpt_path)
    if sha256 != expected_sha256:
        raise DemoSetupError(
            f"{MODEL_NAMES[key]} 체크포인트 sha256이 기대값과 다릅니다\n"
            f"  {ckpt_path}: {sha256}\n  기대값: {expected_sha256}"
        )
    # 2. 학습 설정
    with open(run_dir / "config.json", encoding="utf-8") as f:
        record = json.load(f)
    if record.get("model") != EXPECTED_MODEL or record.get("crop_size") != dc.CROP_SIZE:
        raise DemoSetupError(
            f"{MODEL_NAMES[key]} 학습 설정이 데모와 맞지 않습니다: model={record.get('model')!r}, "
            f"crop_size={record.get('crop_size')!r} (기대: {EXPECTED_MODEL!r}, {dc.CROP_SIZE})"
        )
    # 3. 모델 생성 (train.py와 같게)
    ckpt = train.torch_load(ckpt_path)
    if ckpt["epoch"] != expected_epoch:
        raise DemoSetupError(f"{MODEL_NAMES[key]} 체크포인트 epoch {ckpt['epoch']} ≠ 기대 {expected_epoch}")
    model = train.build_model({**record, "pretrained": False})
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.to(device)
    # 4. Grad-CAM (모델마다 한 번)
    gradcam = GradCAM(model, model.layer4)
    print(f"[시작] {MODEL_NAMES[key]}: {ckpt_path} sha256={sha256} epoch={ckpt['epoch']} "
          f"model={record['model']} crop_size={record['crop_size']}")
    return {
        "key": key,
        "name": MODEL_NAMES[key],
        "path": str(ckpt_path),
        "sha256": sha256,
        "epoch": ckpt["epoch"],
        "model": model,
        "gradcam": gradcam,
        "device": device,
    }


def load_models(baseline_run_dir, aug_run_dir, baseline_sha256: str, aug_sha256: str, expected_epoch: int = 17) -> dict:
    """두 모델을 검사·로드한다. 기대값과 다르면 DemoSetupError로 멈춘다. 반환: {"baseline": ..., "aug": ...}"""
    import gradio as gr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("데모 시작:", time.strftime("%Y-%m-%d %H:%M:%S"))
    models = {
        "baseline": _load_one("baseline", baseline_run_dir, baseline_sha256, expected_epoch, device),
        "aug": _load_one("aug", aug_run_dir, aug_sha256, expected_epoch, device),
    }
    print("실행 환경:", json.dumps(train.env_info(), ensure_ascii=False))
    print("gradio:", gr.__version__)
    print("장치:", device)
    print("=" * 60, flush=True)
    return models


# ---------------------------------------------------------------- 요청마다 (처리 방식 2)


def analyze(models: dict, path) -> dict:
    """이미지 파일 하나를 두 모델로 판정하고 Grad-CAM 원시 지도를 얻는다.

    열 수 없는 파일이면 UnidentifiedImageError·OSError, 256 미만이면 CropSizeError를 그대로 올린다.
    반환: {"size": (W, H), "box": (x, y, 256, 256), "crop": 크롭 PIL, "image": 원본 RGB PIL(판정 영역 그림용),
           "models": {key: {"logit", "cam", "seconds"}}}
    """
    with Image.open(path) as img:
        image = img.convert("RGB")  # EXIF 회전은 적용하지 않음 (SPEC-02 평가 경로와 같게)
    width, height = image.size
    box = dc.judgement_box(width, height)
    crop = transforms.eval_crop(image, dc.CROP_SIZE, path)
    x = TO_TENSOR(crop).unsqueeze(0)

    results = {}
    for key in MODEL_KEYS:
        entry = models[key]
        device = entry["device"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logit, cam = entry["gradcam"](x.to(device))  # forward 한 번에 로짓과 원시 지도 (no_grad 쓰지 않음)
        if device.type == "cuda":
            torch.cuda.synchronize()
        results[key] = {"logit": logit, "cam": cam, "seconds": time.perf_counter() - start}
    return {"size": (width, height), "box": box, "crop": crop, "image": image, "models": results}


# ---------------------------------------------------------------- Gradio (처리 방식 3)


def _empty_detail(message: str = "") -> tuple:
    """상세 화면 출력 6개 (판정 영역 그림, box 문구, 베이스라인 문구·히트맵, 증강 문구·히트맵)에 안내 문구만."""
    return None, message, "", None, "", None


def process_file(models: dict, order: int, path) -> tuple[list, tuple]:
    """파일 하나를 판정해 (요약 표 한 줄, 상세 화면 출력 6개)를 돌려주고 [요청] 로그 한 줄을 남긴다.

    열 수 없거나 256 미만이면 그 줄에 안내 문구만 쓴다 (다른 파일은 계속 처리).
    """
    start = time.perf_counter()
    name = os.path.basename(path)
    n_bytes = os.path.getsize(path)
    sha256 = cam_overlay.file_sha256(path)  # 완료 기준 B2: 업로드 파일과 같은지 로그로 확인
    head = f"[요청] 파일 {name}, {n_bytes} B, sha256={sha256}"
    try:
        result = analyze(models, path)
    except transforms.CropSizeError:
        with Image.open(path) as img:
            width, height = img.size
        print(f"{head}, 크기 {width}×{height}, 256 미만으로 판정 안 함", flush=True)
        message = dc.crop_error_message(width, height)
        return dc.summary_row(order, name, (width, height), error=message), _empty_detail(message)
    except (UnidentifiedImageError, OSError) as e:
        print(f"{head}, 열기 실패 ({type(e).__name__})", flush=True)
        message = dc.open_error_message()
        return dc.summary_row(order, name, None, error=message), _empty_detail(message)

    width, height = result["size"]
    box = result["box"]
    detail = [dc.box_preview(result["image"], box), dc.box_markdown(width, height, box)]
    scores = []
    for key in MODEL_KEYS:
        r = result["models"][key]
        heatmap, cam_max = dc.heatmap_overlay(result["crop"], r["cam"])
        detail += [dc.model_markdown(MODEL_NAMES[key], r["logit"], cam_max), heatmap]
        scores.append(
            f"{MODEL_NAMES[key]} logit={r['logit']:.6g} score={dc.sigmoid(r['logit']):.3f} "
            f"cam_max={cam_max:.4g} {r['seconds']:.3f}s"
        )
    total = time.perf_counter() - start
    print(f"{head}, 크기 {width}×{height}, 판정 영역 {box}, " + ", ".join(scores) + f", 총 {total:.3f}s", flush=True)
    logits = tuple(result["models"][key]["logit"] for key in MODEL_KEYS)
    return dc.summary_row(order, name, (width, height), logits=logits), tuple(detail)


def _summary_table(rows):
    import pandas as pd

    return pd.DataFrame(rows, columns=dc.SUMMARY_COLUMNS)


def make_handlers(models: dict):
    """(판정 버튼 처리 함수, 드롭다운 처리 함수). 결과는 판정 때 한 번만 계산해 gr.State에 둔다."""
    import gradio as gr

    def finish(state: dict, rows, message: str = ""):
        choices = list(state)
        first = state[choices[0]] if choices else _empty_detail(message)
        dropdown = gr.Dropdown(choices=choices, value=choices[0] if choices else None)
        return (state, _summary_table(rows), dropdown, *first)

    def run(files):
        if not files:
            return finish({}, [], "파일을 올려 주세요.")
        paths = [getattr(f, "name", f) for f in files]
        if len(paths) > dc.MAX_FILES:
            print(f"[묶음] {len(paths)}장, {dc.MAX_FILES}장 초과로 처리 안 함", flush=True)
            return finish({}, [], dc.too_many_message(len(paths)))
        start = time.perf_counter()
        state, rows = {}, []
        for order, path in enumerate(dc.order_files(paths), start=1):
            row, detail = process_file(models, order, path)
            rows.append(row)
            state[f"{order}. {os.path.basename(path)}"] = detail
        print(f"[묶음] {len(paths)}장, 총 {time.perf_counter() - start:.3f}s", flush=True)
        return finish(state, rows)

    def select(choice, state):
        # 모델을 다시 돌리지 않고 State에서 꺼내 상세 화면만 다시 그린다
        if not state or choice not in state:
            return _empty_detail()
        return state[choice]

    return run, select


def build_ui(models: dict):
    import gradio as gr

    run, select = make_handlers(models)
    with gr.Blocks(title="AI 생성 이미지 판별 데모 (SPEC-06)") as ui:
        gr.Markdown(
            "## AI 생성 이미지 판별 데모\n"
            f"사진을 올리면(최대 {dc.MAX_FILES}장) 두 모델(베이스라인·압축 증강)의 판정과 Grad-CAM 히트맵을 보여줍니다."
        )
        state = gr.State({})
        with gr.Row():
            file_in = gr.File(label="이미지 파일", file_count="multiple", file_types=["image"], type="filepath")
            run_btn = gr.Button("판정", variant="primary")
        table = gr.Dataframe(value=_summary_table([]), headers=dc.SUMMARY_COLUMNS, interactive=False, wrap=True)
        gr.Markdown(dc.NOTICE_LINE)
        choice = gr.Dropdown(label="상세 보기", choices=[], value=None, interactive=True)
        box_img = gr.Image(label="판정 영역", type="pil", format="png", interactive=False)
        box_md = gr.Markdown()
        with gr.Row():
            with gr.Column():
                base_md = gr.Markdown()
                base_img = gr.Image(label="베이스라인 히트맵", type="pil", format="png", interactive=False)
            with gr.Column():
                aug_md = gr.Markdown()
                aug_img = gr.Image(label="증강 히트맵", type="pil", format="png", interactive=False)
        with gr.Accordion(dc.LIMITS_TITLE, open=False):
            gr.Markdown(dc.escape_markdown_tilde(dc.LIMITS_MARKDOWN))

        detail = [box_img, box_md, base_md, base_img, aug_md, aug_img]
        run_btn.click(run, inputs=file_in, outputs=[state, table, choice, *detail])
        choice.input(select, inputs=[choice, state], outputs=detail)
    return ui


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="SPEC-06 Gradio 데모")
    parser.add_argument("--baseline-run-dir", required=True)
    parser.add_argument("--aug-run-dir", required=True)
    parser.add_argument("--baseline-sha256", required=True)
    parser.add_argument("--aug-sha256", required=True)
    parser.add_argument("--expected-epoch", type=int, default=17)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    models = load_models(
        args.baseline_run_dir, args.aug_run_dir, args.baseline_sha256, args.aug_sha256, args.expected_epoch
    )
    build_ui(models).launch(share=args.share)


if __name__ == "__main__":
    main()
