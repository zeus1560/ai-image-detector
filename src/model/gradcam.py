"""Grad-CAM 시각화 (SPEC-05).

실행
- Grad-CAM: python -m src.model.gradcam --config <설정 JSON 경로>
- 모델 비교(세트 P, C2): python -m src.model.gradcam --compare <베이스라인 cam 폴더> <증강 cam 폴더>

torch·matplotlib가 필요해 Colab에서만 실행한다. torch가 필요 없는 로직은 cam_select.py(설정·선정·사전 검사),
cam_overlay.py(업샘플·배치·정규화·비교 입력 검사)에 있고 로컬 pytest로 확인한다 (완료 기준 A).

출력 (run_dir/gradcam/{cam_name}/)
- cam_config.json, selection.csv, cam_stats.csv, maps.npz, images/, cam_log.txt
그림의 글자는 영어로 쓴다 (Colab 기본 글꼴에 한글이 없어 글자가 깨지기 때문).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from . import cam_overlay as co  # noqa: E402
from . import cam_select as cs  # noqa: E402
from . import eval_report as er  # noqa: E402
from .config import TRAIN_GENERATORS_KEY, check_same_setup  # noqa: E402
from .dataset import ManifestDataset  # noqa: E402
from .eval_config import check_manifest_version  # noqa: E402
from .evaluate import _LogSink, _Tee, file_sha256, load_train_record  # noqa: E402
from .resume import MANIFEST_KEY  # noqa: E402
from .train import IMAGENET_MEAN, IMAGENET_STD, build_model, env_info, torch_load  # noqa: E402
from .transforms import CropWrapper, eval_crop  # noqa: E402

TARGET_LAYER = "layer4"  # 처리 방식 3. 바꾸려면 스펙부터 고친다
CMAP = "jet"  # 고정 색 지도 하나 (처리 방식 4)
OVERLAY_ALPHA = 0.5
LABEL_NAMES = {0: "real", 1: "fake"}
STATS_FLOAT_FORMAT = "%.17g"


# ---------------------------------------------------------------- Grad-CAM


class GradCAM:
    """대상 층의 forward hook으로 활성값 A를, A 텐서의 backward hook으로 기울기 G를 받는다 (처리 방식 3).

    pytorch-grad-cam을 쓰지 않는 이유: 내부에서 이미지별로 정규화해 원시 크기를 잃는다.
    """

    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._backward_hook)

    def _backward_hook(self, grad):
        self.gradients = grad

    def __call__(self, x) -> tuple[float, np.ndarray]:
        """x: (1, 3, H, W). 반환: (fake 로짓, 원시 지도 h × w float64)."""
        self.activations = self.gradients = None
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).reshape(())  # 출력 (1, 1) = fake 로짓 그대로
        logit.backward()
        A = self.activations.detach()[0]  # C × h × w
        G = self.gradients.detach()[0]
        weights = G.mean(dim=(1, 2))  # w_c = G_c의 h·w 평균
        cam = torch.relu((weights[:, None, None] * A).sum(dim=0))
        return float(logit.detach().cpu()), cam.double().cpu().numpy()

    def remove(self) -> None:
        self._handle.remove()


# ---------------------------------------------------------------- 그림


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))


def _draw_panel(ax, image: Image.Image, norm_cam: np.ndarray, crop_size, title: str, no_evidence: bool) -> None:
    """원본 이미지 위 평가 크롭 상자에만 정규화 지도를 겹치고 상자 테두리를 그린다."""
    canvas, (x, y, bw, bh) = co.place_on_image(norm_cam, image.width, image.height, crop_size)
    outside = np.ones_like(canvas, dtype=bool)
    outside[y : y + bh, x : x + bw] = False
    ax.imshow(np.asarray(image), interpolation="nearest")
    ax.imshow(
        np.ma.masked_where(outside, canvas),
        cmap=CMAP,
        vmin=0.0,
        vmax=1.0,
        alpha=OVERLAY_ALPHA,
        interpolation="nearest",
    )
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), bw, bh, fill=False, edgecolor="white", linewidth=1.5))
    if no_evidence:
        ax.text(
            0.5, 0.5, "no evidence\n(cam max = 0)", transform=ax.transAxes,
            ha="center", va="center", color="white", fontsize=8, backgroundcolor="black",
        )
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def _colorbar(fig, axes, scale_label: str) -> None:
    sm = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=CMAP)
    fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02, label=scale_label)


def _panel_title(head: str, stat) -> str:
    mark = " *pred_mismatch" if bool(stat.get("pred_mismatch", False)) else ""
    return (
        f"{head}\nlabel {LABEL_NAMES[int(stat['label'])]}  pred {LABEL_NAMES[int(stat['pred'])]}{mark}\n"
        f"score {stat['score']:.3f}  cam_max {stat['cam_max']:.3g}"
    )


def _open_rgb(data_root: Path, path: str) -> Image.Image:
    with Image.open(data_root / path) as img:
        return img.convert("RGB")


def save_set_g_figures(selection, stats, maps, data_root, crop_size, image_dir: Path) -> None:
    """세트 G: 그룹별 그림 한 장, 이미지별 척도."""
    for name, *_ in cs.G_GROUPS:
        rows = selection[selection["group"] == name]
        n = max(len(rows), 1)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 1.0, 3.4), squeeze=False)
        axes = axes[0]
        if len(rows) == 0:
            axes[0].text(0.5, 0.5, f"{name}: no rows", ha="center", va="center")
            axes[0].axis("off")
        for ax, (_, row) in zip(axes, rows.iterrows()):
            ri = int(row["row_index"])
            norm, peak = co.normalize_per_image(maps[ri])
            stat = stats.loc[ri]
            title = _panel_title(f"row {ri}", {**stat.to_dict(), "label": row["label"]})
            _draw_panel(ax, _open_rgb(data_root, row["path"]), norm, crop_size, title, peak <= 0)
        _colorbar(fig, list(axes), "scale: per-image (each image max = 1)")
        fig.suptitle(f"set G: {name} ({len(rows)} images), target = fake logit, layer4", fontsize=9)
        fig.savefig(image_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _draw_p_row(axes, rows, stats, maps, data_root, crop_size) -> float:
    """세트 P 한 줄(original + conditions)을 줄 공통 척도로 그린다. 반환: 줄의 원시 최대값."""
    norms, peak = co.normalize_shared([maps[int(ri)] for ri in rows["row_index"]])
    for ax, norm, (_, row) in zip(axes, norms, rows.iterrows()):
        stat = stats.loc[int(row["row_index"])]
        title = _panel_title(f"{row['condition']} (row {int(row['row_index'])})", {**stat.to_dict(), "label": row["label"]})
        _draw_panel(ax, _open_rgb(data_root, row["path"]), norm, crop_size, title, peak <= 0)
    return peak


def save_set_p_figures(selection, stats, maps, data_root, crop_size, image_dir: Path) -> None:
    """세트 P: origin_id별 그림 한 장, 줄(original + conditions) 공통 척도."""
    for oid in dict.fromkeys(selection["group"]):
        rows = selection[selection["group"] == oid]
        n = len(rows)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 1.0, 3.4), squeeze=False)
        peak = _draw_p_row(axes[0], rows, stats, maps, data_root, crop_size)
        _colorbar(fig, list(axes[0]), "scale: shared across row (row max = 1)")
        first = rows.iloc[0]
        fig.suptitle(
            f"set P: origin {oid} ({LABEL_NAMES[int(first['label'])]}, {first['generator']}), row raw max {peak:.3g}",
            fontsize=9,
        )
        fig.savefig(image_dir / f"{_safe_name(oid)}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- 실행 (처리 방식 1)


def run(config: dict, sink: _LogSink | None = None) -> Path:
    run_dir = Path(config["run_dir"])

    # 1. 학습 기록 (모델 이름·crop_size는 여기서 읽는다)
    record = load_train_record(run_dir)
    train_generators = record.get(TRAIN_GENERATORS_KEY)

    # 2. 출력 폴더가 이미 있으면 멈춘다 (만드는 것은 검사가 끝난 뒤)
    out_dir = cs.cam_output_dir(config)
    cs.ensure_cam_dir_absent(out_dir)

    # 3. ManifestDataset 한 번 (manifest 검사 포함) + manifest 버전 확인
    base = ManifestDataset(
        config["manifest_path"],
        config["data_root"],
        source=config["source"],
        condition=None,
        split=config["split"],
        transform=None,
    )
    if len(base.df) == 0:
        raise ValueError(f"행이 없습니다 (split={config['split']}, source={config['source']})")
    version_msg = check_manifest_version(
        base.df, config["split"], base.manifest_sha256, record[MANIFEST_KEY], config["train_manifest_path"]
    )
    print(version_msg)

    ckpt_path = run_dir / f"{config['checkpoint']}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"체크포인트가 없습니다: {ckpt_path}")
    ckpt_sha256 = file_sha256(ckpt_path)

    # 4·5. 세트 G 사전 검사 → 선정
    extra = {}
    predictions = None
    if config["set"] == "G":
        pred_path = Path(config["predictions_path"])
        eval_record_path = pred_path.parent / "eval_config.json"
        if not eval_record_path.is_file():
            raise FileNotFoundError(f"predictions.csv 옆에 평가 기록이 없습니다: {eval_record_path}")
        with open(eval_record_path, encoding="utf-8") as f:
            eval_record = json.load(f)
        cs.check_eval_record(
            eval_record,
            {
                "checkpoint_sha256": ckpt_sha256,
                "split": config["split"],
                "source": config["source"],
                "manifest_sha256": base.manifest_sha256,
            },
        )
        print(f"평가 기록 확인 통과: {eval_record_path} (eval_name={eval_record.get('eval_name')})")
        predictions = er.read_predictions(pred_path)
        extra = {"predictions_sha256": file_sha256(pred_path), "eval_name": eval_record.get("eval_name")}
        selection = cs.select_set_g(predictions, config["source"], train_generators, config["seed"], config["k"])
        print(cs.check_selection_paths(selection, base.df))
    else:
        selection = cs.select_set_p(
            base.df, config["split"], config["source"], config["conditions"],
            train_generators, config["seed"], config["k"],
        )
    if len(selection) == 0:
        raise ValueError("선정된 행이 없습니다")

    # 검사 통과 → 출력 폴더, 로그 파일, selection.csv
    cs.create_cam_dir(out_dir)
    with open(out_dir / "cam_log.txt", "w", encoding="utf-8") as log_file:
        if sink is not None:
            sink.attach(log_file)
        try:
            cs.write_selection(out_dir / "selection.csv", selection)
            # 이후 단계는 저장한 selection.csv만 읽는다 (히트맵을 본 뒤 선정을 바꿀 수 없게)
            selection = cs.read_selection(out_dir / "selection.csv")
            _compute(config, record, base, selection, predictions, ckpt_path, ckpt_sha256, extra, out_dir)
        except BaseException:
            traceback.print_exc(file=log_file)
            raise
        finally:
            if sink is not None:
                sink.detach()
    return out_dir


def _compute(config, record, base, selection, predictions, ckpt_path, ckpt_sha256, extra, out_dir: Path) -> None:
    ckpt = torch_load(ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = env_info()
    crop_size = record["crop_size"]
    data_root = Path(config["data_root"])

    cam_record = {
        **config,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_epoch": ckpt["epoch"],
        "manifest_sha256": base.manifest_sha256,
        "train_manifest_sha256": record[MANIFEST_KEY],
        "train_model": record["model"],
        "train_crop_size": crop_size,
        "target_layer": TARGET_LAYER,
        **extra,
        "device": str(device),
        **env,
    }
    with open(out_dir / "cam_config.json", "w", encoding="utf-8") as f:
        json.dump(cam_record, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("Grad-CAM 시작:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("설정:", json.dumps(config, ensure_ascii=False))
    print(f"학습 기록: model={record['model']}, crop_size={crop_size}, "
          f"train_generators={record.get(TRAIN_GENERATORS_KEY)}")
    print(f"체크포인트: {ckpt_path} (epoch {ckpt['epoch']}, sha256={ckpt_sha256})")
    print("manifest_sha256:", base.manifest_sha256)
    if extra:
        print(f"predictions: {config['predictions_path']} (sha256={extra['predictions_sha256']}, eval_name={extra['eval_name']})")
    counts = selection.groupby("group", sort=False).size()
    print(f"선정 {len(selection)}행 (set {config['set']}, seed {config['seed']}, k {config['k']}): "
          + ", ".join(f"{g} {n}" for g, n in counts.items()))
    print("장치:", device, f"({env['gpu_name']})" if env["gpu_name"] else "")
    if device.type != "cuda":
        print("경고: GPU 없음, CPU로 실행합니다 (Colab 런타임 유형을 확인하세요)")
    print("실행 환경:", json.dumps(env, ensure_ascii=False))

    model = build_model({**record, "pretrained": False})
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    gradcam = GradCAM(model, getattr(model, TARGET_LAYER))

    # 6. 평가 크롭 → ToTensor → Normalize (리사이즈 없음). CropWrapper(mode="eval") 텐서와 같은지 함께 확인
    to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    reference = CropWrapper(base, crop_size, "eval", record["seed"], to_tensor)
    positions = base.df.index.get_indexer(selection["row_index"])
    if (positions < 0).any():
        raise RuntimeError("selection.csv의 row_index가 manifest(이번 split·source)에 없습니다")

    csv_rows = predictions.set_index("row_index") if predictions is not None else None
    stats, maps, input_diff = [], {}, 0.0
    for pos, (_, row) in zip(positions, selection.iterrows()):
        ri = int(row["row_index"])
        image = _open_rgb(data_root, row["path"])
        x = to_tensor(eval_crop(image, crop_size, row["path"]))
        ref, _, ref_ri = reference[int(pos)]
        if ref_ri != ri:
            raise RuntimeError(f"CropWrapper 행 번호가 다릅니다: {ref_ri} ≠ {ri}")
        input_diff = max(input_diff, float((x - ref).abs().max()))

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logit, cam = gradcam(x.unsqueeze(0).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        maps[ri] = cam
        pred = int(logit >= 0)
        stat = {
            "row_index": ri,
            "group": row["group"],
            "logit": logit,
            "score": float(er.sigmoid(logit)),
            "pred": pred,
        }
        if csv_rows is not None:
            stat["csv_logit"] = float(csv_rows.at[ri, "logit"])
            stat["pred_mismatch"] = pred != int(csv_rows.at[ri, "pred"])
        stat.update(
            cam_max=float(cam.max()), cam_mean=float(cam.mean()),
            map_h=cam.shape[0], map_w=cam.shape[1], seconds=seconds,
        )
        stats.append(stat)
    gradcam.remove()

    stats = pd.DataFrame(stats)
    stats.to_csv(out_dir / "cam_stats.csv", index=False, float_format=STATS_FLOAT_FORMAT, lineterminator="\n")
    np.savez(out_dir / "maps.npz", **{str(ri): cam for ri, cam in maps.items()})

    # 로그: 입력 확인, 지도 크기, 로짓 비교, 시간
    print(f"입력 텐서 확인: CropWrapper(mode=eval) 대비 최대 차이 {input_diff:g} ({len(selection)}장)")
    sizes = sorted({(int(h), int(w)) for h, w in zip(stats["map_h"], stats["map_w"])})
    print("지도 크기:", ", ".join(f"{h}×{w}" for h, w in sizes))
    if sizes == [(1, 1)]:
        print("지도 1×1: 위치 정보 없음, 해석하지 않음")
    if csv_rows is not None:
        diff = (stats["logit"] - stats["csv_logit"]).abs()
        print(f"로짓 재계산: predictions.csv 대비 최대 절대 차이 {diff.max():.3g}, "
              f"pred가 다른 행 {int(stats['pred_mismatch'].sum())}개 (그룹은 predictions.csv 기준 유지)")
    print(f"장당 시간: 평균 {stats['seconds'].mean():.4f}s, 최대 {stats['seconds'].max():.4f}s (장치 {device})")
    n_zero = int((stats["cam_max"] <= 0).sum())
    if n_zero:
        print(f"cam_max 0인 이미지 {n_zero}장 (그림에 no evidence 표시)")

    # 7. 그림
    image_dir = out_dir / "images"
    image_dir.mkdir()
    stats_by_row = stats.set_index("row_index")
    if config["set"] == "G":
        save_set_g_figures(selection, stats_by_row, maps, data_root, crop_size, image_dir)
    else:
        save_set_p_figures(selection, stats_by_row, maps, data_root, crop_size, image_dir)
    print(f"그림 {len(list(image_dir.glob('*.png')))}장 → {image_dir}")
    print("결과 폴더:", out_dir)
    print("Grad-CAM 끝:", time.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------------------------------------------------------- 모델 비교 (처리 방식 5)


def _load_cam_run(cam_dir: Path) -> dict:
    with open(cam_dir / "cam_config.json", encoding="utf-8") as f:
        cam_record = json.load(f)
    if cam_record["set"] != "P":
        raise ValueError(f"모델 비교는 세트 P 실행만 받습니다: {cam_dir} (set={cam_record['set']})")
    with open(Path(cam_record["run_dir"]) / "config.json", encoding="utf-8") as f:
        train_record = json.load(f)
    with np.load(cam_dir / "maps.npz") as npz:
        maps = {int(k): npz[k] for k in npz.files}
    stats = pd.read_csv(cam_dir / "cam_stats.csv").set_index("row_index")
    return {"cam": cam_record, "train": train_record, "maps": maps, "stats": stats}


def compare(base_cam_dir, aug_cam_dir) -> Path:
    """베이스라인·증강 모델의 세트 P 실행을 origin_id마다 위아래 두 줄로 그린다.

    출력: {증강 cam 폴더}/compare_{베이스라인 cam_name}/ (이미 있으면 에러)
    """
    base_cam_dir, aug_cam_dir = Path(base_cam_dir), Path(aug_cam_dir)
    sha = co.check_same_selection(base_cam_dir / "selection.csv", aug_cam_dir / "selection.csv")
    print(f"selection.csv sha256 같음: {sha}")
    base, aug = _load_cam_run(base_cam_dir), _load_cam_run(aug_cam_dir)
    for w in check_same_setup(base["train"], aug["train"]):
        print("[경고]", w)
    print("check_same_setup 통과")

    out_dir = aug_cam_dir / f"compare_{base['cam']['cam_name']}"
    cs.create_cam_dir(out_dir)
    with open(out_dir / "compare_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {"baseline_cam_dir": str(base_cam_dir), "augmented_cam_dir": str(aug_cam_dir), "selection_sha256": sha},
            f, ensure_ascii=False, indent=2,
        )

    selection = cs.read_selection(aug_cam_dir / "selection.csv")
    data_root = Path(aug["cam"]["data_root"])
    crop_size = aug["train"]["crop_size"]
    for oid in dict.fromkeys(selection["group"]):
        rows = selection[selection["group"] == oid]
        n = len(rows)
        fig, axes = plt.subplots(2, n, figsize=(2.6 * n + 1.0, 6.8), squeeze=False)
        peaks = []
        for axes_row, run_, name in ((axes[0], base, "baseline"), (axes[1], aug, "augmented")):
            peak = _draw_p_row(axes_row, rows, run_["stats"], run_["maps"], data_root, crop_size)
            axes_row[0].text(-0.08, 0.5, name, transform=axes_row[0].transAxes, rotation=90, ha="right", va="center")
            peaks.append(peak)
        _colorbar(fig, list(axes.ravel()), "scale: shared within each model row (row max = 1)")
        fig.suptitle(
            f"origin {oid}: baseline row raw max {peaks[0]:.3g} / augmented row raw max {peaks[1]:.3g}",
            fontsize=9,
        )
        fig.savefig(out_dir / f"{_safe_name(oid)}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"비교 그림 {len(list(out_dir.glob('*.png')))}장 → {out_dir}")
    return out_dir


# ---------------------------------------------------------------- main


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="SPEC-05 Grad-CAM")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="Grad-CAM 설정 JSON 경로 (src/model/configs/*_cam_*.json)")
    group.add_argument("--compare", nargs=2, metavar=("BASE_CAM_DIR", "AUG_CAM_DIR"), help="세트 P 모델 비교")
    args = parser.parse_args(argv)

    if args.compare:
        compare(*args.compare)
        return

    config = cs.load_cam_config(args.config)
    # 출력 폴더를 만들기 전의 에러는 화면에만 나온다 (폴더를 남기지 않기 위함, evaluate.py와 같음)
    sink = _LogSink()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(old_stdout, sink)
    sys.stderr = _Tee(old_stderr, sink)
    try:
        run(config, sink)
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()
