"""Grad-CAM 설정 검사, 세트 G·P 선정, selection.csv 읽기·쓰기, 세트 G 사전 검사 (SPEC-05 입력 1, 처리 방식 1·2).

torch를 import하지 않는다 (로컬 pytest로 확인하기 위해 gradcam.py와 분리).

- load_cam_config: 필수 키, split·checkpoint·set·conditions 검사
- cam_output_dir / ensure_cam_dir_absent / create_cam_dir: run_dir/gradcam/{cam_name}/
- select_set_g: predictions.csv에서 TP·TN·FP·FN 그룹별 선정
- select_set_p: manifest에서 (label, generator) 그룹별 origin_id 선정 + 조건별 행 묶기
- check_eval_record / check_selection_paths: 세트 G 사전 검사 (처리 방식 1-4)
- write_selection / read_selection: selection.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError
from .dataset import LABEL_TO_INDEX
from .eval_config import OutputExistsError
from .manifest import MAX_EXAMPLES

REQUIRED_KEYS = [
    "cam_name",
    "run_dir",
    "checkpoint",  # "best" 또는 "last"
    "manifest_path",
    "data_root",
    "split",  # "val" 또는 "test"
    "source",
    "set",  # "G" 또는 "P"
    "seed",
    "k",
]
SET_REQUIRED_KEYS = {
    "G": ["predictions_path"],
    "P": ["conditions"],
}
OPTIONAL_KEYS = ["train_manifest_path"]

ALLOWED_SPLITS = ("val", "test")
ALLOWED_CHECKPOINTS = ("best", "last")
ALLOWED_SETS = tuple(SET_REQUIRED_KEYS)

ORIGINAL = "original"
# 원본 중앙 크롭과 같은 영역·배율이 아니거나(resize50, kakao, sns_sim) 쌍의 기준(original)이라 conditions에 둘 수 없다
FORBIDDEN_CONDITIONS = (ORIGINAL, "resize50", "kakao", "sns_sim")

# 세트 G 그룹: (그룹 번호 = 목록 순서, 이름, label, pred)
G_GROUPS = [("TP", 1, 1), ("TN", 0, 0), ("FP", 0, 1), ("FN", 1, 0)]

SELECTION_COLUMNS = ["set", "group", "row_index", "path", "origin_id", "label", "generator", "condition", "gray"]
GRAY_VALUES = {"True": True, "False": False}

# 세트 G 사전 검사에서 평가 기록(eval_config.json)과 같아야 하는 키 (처리 방식 1-4)
EVAL_CHECK_KEYS = ("checkpoint_sha256", "split", "source", "manifest_sha256")


class SelectionError(ValueError):
    """선정 입력이 규칙을 어길 때 (세트 P 조건 행 누락·중복 등)."""


class CamPrecheckError(ValueError):
    """세트 G 사전 검사 실패 (평가 기록 불일치, path 불일치)."""


# ---------------------------------------------------------------- 설정


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_cam_config(path) -> dict:
    """Grad-CAM 설정 JSON을 읽고 검사한다 (입력 1).

    - 공통 필수 키, set별 필수 키가 빠지면 빠진 이름을 모두 담아 ConfigError
    - split은 val/test만, checkpoint는 best/last만, split=test면 best만
    - set은 "G" 또는 "P"
    - conditions(세트 P): 비지 않은 문자열 목록, 중복 없음, original·resize50·kakao·sns_sim 금지
    - k는 1 이상 정수, seed는 정수
    - train_manifest_path가 없으면 None으로 채운다
    """
    with open(Path(path), encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ConfigError(f"Grad-CAM 설정 파일의 최상위는 JSON 객체여야 합니다 (파일: {path})")

    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise ConfigError(f"Grad-CAM 설정 파일에 필수 키가 없습니다: {', '.join(missing)} (파일: {path})")

    if config["set"] not in ALLOWED_SETS:
        raise ConfigError(f"set은 {' 또는 '.join(ALLOWED_SETS)}만 허용합니다: {config['set']!r} (파일: {path})")
    missing = [k for k in SET_REQUIRED_KEYS[config["set"]] if k not in config]
    if missing:
        raise ConfigError(
            f"set={config['set']} 설정에 필수 키가 없습니다: {', '.join(missing)} (파일: {path})"
        )

    if config["split"] not in ALLOWED_SPLITS:
        raise ConfigError(
            f"split은 {' 또는 '.join(ALLOWED_SPLITS)}만 허용합니다: {config['split']!r} (파일: {path})"
        )
    if config["checkpoint"] not in ALLOWED_CHECKPOINTS:
        raise ConfigError(
            f"checkpoint는 {' 또는 '.join(ALLOWED_CHECKPOINTS)}만 허용합니다: {config['checkpoint']!r} (파일: {path})"
        )
    if config["split"] == "test" and config["checkpoint"] != "best":
        raise ConfigError(
            f"split=test는 checkpoint=best만 허용합니다: {config['checkpoint']!r} (파일: {path}). "
            "test에서 체크포인트를 고르면 test로 모델을 선택하는 셈입니다."
        )
    if not _is_int(config["k"]) or config["k"] < 1:
        raise ConfigError(f"k는 1 이상 정수여야 합니다: {config['k']!r} (파일: {path})")
    if not _is_int(config["seed"]):
        raise ConfigError(f"seed는 정수여야 합니다: {config['seed']!r} (파일: {path})")

    if config["set"] == "P":
        check_conditions(config["conditions"])

    for k in OPTIONAL_KEYS:
        config.setdefault(k, None)
    return config


def check_conditions(conditions) -> None:
    """세트 P conditions 검사. 어기면 이유를 담아 ConfigError."""
    if not isinstance(conditions, list) or len(conditions) == 0:
        raise ConfigError(f"conditions는 비지 않은 조건 이름 목록이어야 합니다: {conditions!r}")
    non_str = [c for c in conditions if not isinstance(c, str) or c == ""]
    if non_str:
        raise ConfigError(f"conditions에 문자열이 아니거나 빈 값이 있습니다: {non_str!r}")
    dups = sorted({c for c in conditions if conditions.count(c) > 1})
    if dups:
        raise ConfigError(f"conditions에 중복된 조건이 있습니다: {dups}")
    bad = [c for c in conditions if c in FORBIDDEN_CONDITIONS]
    if bad:
        raise ConfigError(
            f"conditions에 쓸 수 없는 조건이 있습니다: {bad} "
            f"({', '.join(FORBIDDEN_CONDITIONS)}는 원본 중앙 크롭과 쌍을 이루지 않거나 쌍의 기준입니다)"
        )


# ---------------------------------------------------------------- 출력 폴더


def cam_output_dir(config: dict) -> Path:
    """Grad-CAM 결과 폴더: run_dir/gradcam/{cam_name}/"""
    return Path(config["run_dir"]) / "gradcam" / config["cam_name"]


def _exists_error(path: Path) -> OutputExistsError:
    return OutputExistsError(
        f"Grad-CAM 출력 폴더가 이미 있습니다: {path}. 이전 결과를 덮어쓰지 않으려면 cam_name을 바꾸세요."
    )


def ensure_cam_dir_absent(path) -> None:
    """출력 폴더가 이미 있으면 OutputExistsError (만들지는 않는다, 처리 방식 1-2)."""
    path = Path(path)
    if path.exists():
        raise _exists_error(path)


def create_cam_dir(path) -> Path:
    """출력 폴더를 만든다. 이미 있으면 OutputExistsError. 폴더 안의 파일은 건드리지 않는다."""
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise _exists_error(path) from None
    return path


# ---------------------------------------------------------------- 선정 공통


def pick_rows(rows: pd.DataFrame, seed: int, group_number: int, k: int, group_name: str) -> pd.DataFrame:
    """그룹 하나에서 k행을 고른다 (처리 방식 2 공통).

    rows의 인덱스는 row_index다. row_index 오름차순으로 정렬한 뒤 default_rng([seed, 그룹 번호])의
    choice(n, size=min(k, n), replace=False)로 고르고, row_index 순으로 돌려준다.
    n < k면 전부 고르고 그룹 이름과 n을 출력한다.
    """
    rows = rows.sort_index()
    n = len(rows)
    if n < k:
        print(f"그룹 {group_name}: 행 {n}개 < k={k} → 전부 고름")
    if n == 0:
        return rows
    rng = np.random.default_rng([seed, group_number])
    idx = rng.choice(n, size=min(k, n), replace=False)
    return rows.iloc[np.sort(idx)]


def _fake_filter(df: pd.DataFrame, is_fake: pd.Series, train_generators) -> pd.Series:
    """가짜는 train_generators에 있는 생성기만, 실제는 모두 (train_generators가 None이면 모두)."""
    if train_generators is None:
        return pd.Series(True, index=df.index)
    return ~is_fake | df["generator"].isin(list(train_generators))


# ---------------------------------------------------------------- 세트 G


def select_set_g(predictions: pd.DataFrame, source, train_generators, seed: int, k: int) -> pd.DataFrame:
    """세트 G: predictions 표(read_predictions 결과)에서 TP·TN·FP·FN별 k행을 고른다.

    대상: source 일치, condition == original, gray == False.
    가짜는 train_generators가 있으면 그 생성기만 (없으면 모두), 실제는 모두.
    반환: SELECTION_COLUMNS 표 (그룹 번호 순, 그룹 안은 row_index 순). label은 0/1.
    """
    df = predictions.set_index("row_index", drop=False)
    mask = (df["source"] == source) & (df["condition"] == ORIGINAL) & ~df["gray"].astype(bool)
    df = df[mask]
    df = df[_fake_filter(df, df["label"] == 1, train_generators)]

    parts = []
    for number, (name, label, pred) in enumerate(G_GROUPS):
        group = df[(df["label"] == label) & (df["pred"] == pred)]
        picked = pick_rows(group, seed, number, k, name)
        parts.append(picked.assign(set="G", group=name))
    return _selection_frame(parts)


# ---------------------------------------------------------------- 세트 P


def select_set_p(manifest_rows: pd.DataFrame, split, source, conditions, train_generators, seed: int, k: int) -> pd.DataFrame:
    """세트 P: manifest 행(인덱스 = row_index)에서 (label, generator)별 origin_id k개와 그 조건 행을 고른다.

    대상 original: split·source 일치, condition == original, gray == False.
    가짜는 train_generators가 있으면 그 생성기만. 그룹 번호는 (label, generator) 이름순.
    후보 origin_id마다 original과 conditions의 각 조건이 정확히 한 행씩 있어야 한다 (아니면 SelectionError).
    반환: SELECTION_COLUMNS 표. group = origin_id, 한 origin_id 안은 original → conditions 순.
    """
    rows = manifest_rows[(manifest_rows["split"] == split) & (manifest_rows["source"] == source)]
    orig = rows[(rows["condition"] == ORIGINAL) & ~rows["gray"].astype(bool)]
    orig = orig[_fake_filter(orig, orig["label"] == "fake", train_generators)]

    wanted = [ORIGINAL, *conditions]
    candidates = rows[rows["origin_id"].isin(set(orig["origin_id"])) & rows["condition"].isin(wanted)]
    counts = candidates.groupby(["origin_id", "condition"]).size()
    problems = []
    for oid in sorted(set(orig["origin_id"])):
        for cond in wanted:
            n = int(counts.get((oid, cond), 0))
            if n != 1:
                problems.append(f"{oid} {cond} {n}행")
    if problems:
        raise SelectionError(
            f"세트 P: origin_id마다 {wanted} 조건이 정확히 한 행씩 있어야 합니다. "
            f"어긋난 곳 {len(problems)}개 (origin_id 조건 행 수): {', '.join(problems[:MAX_EXAMPLES])}"
        )

    parts = []
    groups = sorted(set(zip(orig["label"], orig["generator"])))
    for number, (label, generator) in enumerate(groups):
        group = orig[(orig["label"] == label) & (orig["generator"] == generator)]
        picked = pick_rows(group, seed, number, k, f"({label}, {generator})")
        for oid in picked["origin_id"]:
            bundle = [
                candidates[(candidates["origin_id"] == oid) & (candidates["condition"] == cond)]
                for cond in wanted
            ]
            parts.append(pd.concat(bundle).assign(set="P", group=oid))
    selection = _selection_frame(parts, index_is_row=True)
    selection["label"] = selection["label"].map(LABEL_TO_INDEX).astype(np.int64)
    return selection


def _selection_frame(parts, index_is_row: bool = False) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=SELECTION_COLUMNS)
    df = pd.concat(parts)
    if index_is_row:
        df = df.assign(row_index=df.index)
    out = df[SELECTION_COLUMNS].reset_index(drop=True)
    out["row_index"] = out["row_index"].astype(np.int64)
    out["gray"] = out["gray"].astype(bool)
    return out


# ---------------------------------------------------------------- selection.csv


def write_selection(path, selection: pd.DataFrame) -> None:
    if list(selection.columns) != SELECTION_COLUMNS:
        raise ValueError(f"selection 열이 다릅니다: {list(selection.columns)}")
    selection.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def read_selection(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(df.columns) != SELECTION_COLUMNS:
        raise ValueError(f"selection.csv 헤더가 다릅니다: {list(df.columns)} (기대 {SELECTION_COLUMNS})")
    bad = ~df["gray"].isin(GRAY_VALUES)
    if bad.any():
        raise ValueError(f"selection.csv의 gray는 True/False여야 합니다: {sorted(set(df.loc[bad, 'gray']))}")
    df["row_index"] = df["row_index"].astype(np.int64)
    df["label"] = df["label"].astype(np.int64)
    df["gray"] = df["gray"].map(GRAY_VALUES).astype(bool)
    return df


# ---------------------------------------------------------------- 세트 G 사전 검사 (처리 방식 1-4)


def check_eval_record(eval_record: dict, expected: dict) -> None:
    """평가 기록(eval_config.json)의 EVAL_CHECK_KEYS가 expected와 모두 같은지 본다.

    키가 없거나 값이 다르면 모두 모아 CamPrecheckError (키 이름, 기대값, 기록값 출력).
    """
    problems = []
    for key in EVAL_CHECK_KEYS:
        if key not in eval_record:
            problems.append(f"- {key}: 평가 기록에 키가 없음")
        elif eval_record[key] != expected[key]:
            problems.append(f"- {key}: 평가 기록 {eval_record[key]!r} ≠ 이번 실행 {expected[key]!r}")
    if problems:
        raise CamPrecheckError(
            "predictions.csv의 평가 기록이 이번 Grad-CAM 실행과 맞지 않습니다 "
            "(다른 모델·split·manifest의 예측으로 그룹을 나누지 않기 위함)\n" + "\n".join(problems)
        )


def check_selection_paths(selection: pd.DataFrame, manifest_rows: pd.DataFrame) -> str:
    """선정 행마다 manifest(인덱스 = row_index)의 path와 selection(predictions.csv에서 온) path가 같은지 본다.

    다르거나 manifest에 그 row_index가 없으면 CamPrecheckError (row_index와 두 path 출력).
    """
    problems = []
    for row_index, path in zip(selection["row_index"], selection["path"]):
        if row_index not in manifest_rows.index:
            problems.append(f"- row_index {row_index}: manifest(이번 split·source)에 없음, predictions path {path}")
        elif manifest_rows.at[row_index, "path"] != path:
            problems.append(
                f"- row_index {row_index}: manifest path {manifest_rows.at[row_index, 'path']} ≠ predictions path {path}"
            )
    if problems:
        raise CamPrecheckError(
            f"선정 행의 path가 manifest와 다릅니다 ({len(problems)}행)\n" + "\n".join(problems[:MAX_EXAMPLES])
        )
    return f"선정 행 path 확인: {len(selection)}행 모두 manifest와 같음"
