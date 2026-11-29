"""SPEC-05 A: cam_select.py 테스트 (설정 검사, 세트 G·P 선정, selection.csv, 세트 G 사전 검사, 출력 폴더)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.model.cam_select import (
    CamPrecheckError,
    SelectionError,
    cam_output_dir,
    check_eval_record,
    check_selection_paths,
    create_cam_dir,
    ensure_cam_dir_absent,
    load_cam_config,
    read_selection,
    select_set_g,
    select_set_p,
    write_selection,
)
from src.model.config import ConfigError
from src.model.dataset import ManifestDataset
from src.model.eval_config import OutputExistsError
from src.model.tests.conftest import make_row

CONDITIONS = ["jpeg90", "jpeg75", "jpeg50", "jpeg30"]

# ---------------------------------------------------------------- 설정


def full_config(**overrides):
    config = {
        "cam_name": "genimage_baseline_cam_val_G",
        "run_dir": "/content/drive/MyDrive/ai-image-detector-runs/genimage_baseline",
        "checkpoint": "best",
        "manifest_path": "/content/data/manifest.csv",
        "data_root": "/content/data",
        "split": "val",
        "source": "genimage",
        "set": "G",
        "seed": 0,
        "k": 8,
        "predictions_path": "/content/x/predictions.csv",
    }
    config.update(overrides)
    return config


def p_config(**overrides):
    config = full_config(set="P", k=4, conditions=list(CONDITIONS))
    del config["predictions_path"]
    config.update(overrides)
    return config


def write(tmp_path, data):
    p = tmp_path / "cam.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_config_loads(tmp_path):
    config = load_cam_config(write(tmp_path, full_config()))
    assert config["train_manifest_path"] is None
    assert load_cam_config(write(tmp_path, p_config()))["conditions"] == CONDITIONS


def test_missing_keys_listed(tmp_path):
    data = full_config()
    del data["seed"], data["cam_name"]
    with pytest.raises(ConfigError) as exc:
        load_cam_config(write(tmp_path, data))
    assert "seed" in str(exc.value) and "cam_name" in str(exc.value)


def test_set_specific_keys_required(tmp_path):
    data = full_config()
    del data["predictions_path"]
    with pytest.raises(ConfigError, match="predictions_path"):
        load_cam_config(write(tmp_path, data))
    data = p_config()
    del data["conditions"]
    with pytest.raises(ConfigError, match="conditions"):
        load_cam_config(write(tmp_path, data))


def test_split_train_rejected(tmp_path):
    with pytest.raises(ConfigError, match="split"):
        load_cam_config(write(tmp_path, full_config(split="train")))


def test_test_with_last_rejected(tmp_path):
    with pytest.raises(ConfigError, match="test"):
        load_cam_config(write(tmp_path, full_config(split="test", checkpoint="last")))
    assert load_cam_config(write(tmp_path, full_config(split="test")))["checkpoint"] == "best"


def test_unknown_set_rejected(tmp_path):
    with pytest.raises(ConfigError, match="set"):
        load_cam_config(write(tmp_path, full_config(set="X")))


@pytest.mark.parametrize("bad", ["original", "resize50", "kakao", "sns_sim"])
def test_forbidden_conditions_rejected(tmp_path, bad):
    with pytest.raises(ConfigError, match=bad):
        load_cam_config(write(tmp_path, p_config(conditions=["jpeg90", bad])))


# ---------------------------------------------------------------- 세트 G


def pred_row(ri, label, pred, generator=None, condition="original", gray=False, source="genimage"):
    generator = generator or ("sd14" if label == 1 else "real")
    logit = 1.0 if pred == 1 else -1.0
    return {
        "row_index": ri,
        "path": f"images/{ri}.png",
        "label": label,
        "source": source,
        "generator": generator,
        "condition": condition,
        "origin_id": f"o{ri}",
        "logit": logit,
        "score": 1 / (1 + np.exp(-logit)),
        "pred": pred,
        "gray": gray,
    }


def preds(rows):
    return pd.DataFrame(rows)


def groups_of(selection):
    return {g: list(sel["row_index"]) for g, sel in selection.groupby("group")}


def test_g_hand_classification_and_exclusions():
    table = preds(
        [
            pred_row(1, 1, 1),
            pred_row(0, 1, 1),
            pred_row(2, 0, 0),
            pred_row(3, 0, 0),
            pred_row(4, 0, 1),
            pred_row(5, 1, 0),
            pred_row(6, 0, 1, gray=True),  # 흑백 → 빠짐
            pred_row(7, 1, 1, condition="jpeg75"),  # original 아님 → 빠짐
            pred_row(8, 1, 1, generator="midj"),  # train_generators 밖 가짜 → 빠짐
            pred_row(9, 0, 0, source="cifake"),  # source 다름 → 빠짐
        ]
    )
    sel = select_set_g(table, "genimage", ["sd14"], seed=0, k=8)
    assert groups_of(sel) == {"TP": [0, 1], "TN": [2, 3], "FP": [4], "FN": [5]}
    assert list(sel["group"]) == ["TP", "TP", "TN", "TN", "FP", "FN"]  # 그룹 번호 순, 그룹 안 row_index 순
    # train_generators가 없으면(CIFAKE) 모든 생성기의 가짜를 쓴다
    assert 8 in groups_of(select_set_g(table, "genimage", None, seed=0, k=8))["TP"]


def many_rows(n_per_group, offset=0):
    rows, ri = [], offset
    for label, pred in ((1, 1), (0, 0), (0, 1), (1, 0)):
        for _ in range(n_per_group[(label, pred)]):
            rows.append(pred_row(ri, label, pred))
            ri += 1
    return rows


N20 = {(1, 1): 20, (0, 0): 20, (0, 1): 20, (1, 0): 20}


def test_g_deterministic_and_order_invariant():
    table = preds(many_rows(N20))
    a = select_set_g(table, "genimage", None, seed=0, k=8)
    b = select_set_g(table, "genimage", None, seed=0, k=8)
    shuffled = table.sample(frac=1, random_state=123).reset_index(drop=True)
    c = select_set_g(shuffled, "genimage", None, seed=0, k=8)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)
    assert len(a) == 32
    assert list(a["row_index"]) != list(select_set_g(table, "genimage", None, seed=1, k=8)["row_index"])


def test_g_groups_independent_and_small_group_all(capsys):
    base = preds(many_rows(N20))
    # TP 그룹만 30행으로 늘린다 (다른 그룹의 row_index는 그대로 두기 위해 큰 번호로 추가)
    extra = preds([pred_row(1000 + i, 1, 1) for i in range(10)])
    changed = pd.concat([base, extra], ignore_index=True)
    a = groups_of(select_set_g(base, "genimage", None, seed=0, k=8))
    b = groups_of(select_set_g(changed, "genimage", None, seed=0, k=8))
    for g in ("TN", "FP", "FN"):
        assert a[g] == b[g]

    small = preds(many_rows({(1, 1): 20, (0, 0): 20, (0, 1): 3, (1, 0): 20}))
    sel = groups_of(select_set_g(small, "genimage", None, seed=0, k=8))
    assert len(sel["FP"]) == 3
    assert "FP" in capsys.readouterr().out


# ---------------------------------------------------------------- 세트 P


def p_manifest(n_real=6, n_fake=6, extra_rows=(), drop=(), gray_ids=()):
    """manifest 표 (인덱스 = row_index). 원본마다 original + jpeg 4조건 + resize50."""
    rows = []
    specs = [(f"r{i}", "real", "real") for i in range(n_real)]
    specs += [(f"f{i}", "fake", "sd14") for i in range(n_fake)]
    specs += [("m0", "fake", "midj")]
    for oid, label, gen in specs:
        for cond in ["original", *CONDITIONS, "resize50"]:
            if (oid, cond) in drop:
                continue
            rows.append(
                {
                    "path": f"images/{cond}/{oid}.png",
                    "label": label,
                    "source": "genimage",
                    "generator": gen,
                    "origin_id": oid,
                    "condition": cond,
                    "split": "val",
                    "gray": oid in gray_ids,
                }
            )
    rows += list(extra_rows)
    return pd.DataFrame(rows)


def run_p(df, seed=0, k=4, train_generators=("sd14",)):
    return select_set_p(df, "val", "genimage", CONDITIONS, list(train_generators) if train_generators else None, seed, k)


def test_p_deterministic_and_bundled():
    df = p_manifest()
    a, b = run_p(df), run_p(df)
    pd.testing.assert_frame_equal(a, b)
    origins = list(dict.fromkeys(a["group"]))
    assert len(origins) == 8  # (fake, sd14) 4개 + (real, real) 4개. midj는 train_generators 밖
    assert "m0" not in origins
    for oid in origins:
        bundle = a[a["group"] == oid]
        assert list(bundle["condition"]) == ["original", *CONDITIONS]
        assert set(bundle["origin_id"]) == {oid}
        for _, r in bundle.iterrows():
            assert df.loc[r["row_index"], "path"] == r["path"]
    # (label, generator) 이름순: fake 그룹이 먼저
    assert origins[0].startswith("f") and origins[-1].startswith("r")
    assert set(a["label"]) == {0, 1}


def test_p_missing_or_duplicate_condition_raises():
    with pytest.raises(SelectionError, match="f3"):
        run_p(p_manifest(drop=[("f3", "jpeg30")]))
    dup = p_manifest()
    extra = dup[(dup["origin_id"] == "r2") & (dup["condition"] == "jpeg50")]
    with pytest.raises(SelectionError, match="r2"):
        run_p(pd.concat([dup, extra], ignore_index=True))


def test_p_gray_excluded():
    sel = run_p(p_manifest(n_real=3, gray_ids={"r0"}), k=10)
    assert "r0" not in set(sel["group"])
    assert {"r1", "r2"} <= set(sel["group"])


def test_p_gray_variant_still_bundled():
    """보완 1-4: original gray False, jpeg30만 gray True면 에러 없이 다섯 행으로 묶인다 (변형본은 gray로 거르지 않음)."""
    df = p_manifest(n_real=1, n_fake=0)
    df.loc[(df["origin_id"] == "r0") & (df["condition"] == "jpeg30"), "gray"] = True
    sel = run_p(df, k=4)
    bundle = sel[sel["group"] == "r0"]
    assert list(bundle["condition"]) == ["original", "jpeg90", "jpeg75", "jpeg50", "jpeg30"]
    assert list(bundle["gray"]) == [False, False, False, False, True]


def test_p_with_manifest_dataset(build):
    """ManifestDataset.df(파일에서 읽은 표, gray 열 없음 → False)로도 선정된다."""
    rows = []
    for oid, label in (("r0", "real"), ("r1", "real"), ("f0", "fake"), ("f1", "fake")):
        for cond in ["original", *CONDITIONS]:
            rows.append(make_row(oid, label, "val", source="genimage", condition=cond))
    manifest_path, data_root = build(rows)
    ds = ManifestDataset(manifest_path, data_root, source="genimage", split="val")
    sel = run_p(ds.df, k=1)
    assert len(sel) == 2 * (1 + len(CONDITIONS))
    check_selection_paths(sel, ds.df)


# ---------------------------------------------------------------- selection.csv


def test_selection_roundtrip(tmp_path):
    for sel in (
        select_set_g(preds(many_rows(N20)), "genimage", None, seed=0, k=8),
        run_p(p_manifest(gray_ids=set())),
    ):
        path = tmp_path / "selection.csv"
        write_selection(path, sel)
        pd.testing.assert_frame_equal(read_selection(path), sel)


# ---------------------------------------------------------------- 세트 G 사전 검사


EXPECTED = {"checkpoint_sha256": "c1", "split": "val", "source": "genimage", "manifest_sha256": "m1"}


def test_eval_record_all_same_passes():
    check_eval_record({**EXPECTED, "eval_name": "x"}, EXPECTED)


@pytest.mark.parametrize("key", list(EXPECTED))
def test_eval_record_differs_or_missing_raises(key):
    with pytest.raises(CamPrecheckError, match=key):
        check_eval_record({**EXPECTED, key: "other"}, EXPECTED)
    record = dict(EXPECTED)
    del record[key]
    with pytest.raises(CamPrecheckError, match=key):
        check_eval_record(record, EXPECTED)


def test_selection_path_mismatch_raises():
    sel = select_set_g(preds([pred_row(0, 1, 1), pred_row(1, 0, 0)]), "genimage", None, seed=0, k=8)
    manifest = pd.DataFrame({"path": ["images/0.png", "images/1.png"]}, index=[0, 1])
    check_selection_paths(sel, manifest)
    manifest.loc[1, "path"] = "images/other.png"
    with pytest.raises(CamPrecheckError, match="images/other.png"):
        check_selection_paths(sel, manifest)


# ---------------------------------------------------------------- 출력 폴더


def test_output_dir_exists_raises_and_keeps_files(tmp_path):
    config = full_config(run_dir=str(tmp_path / "run"))
    out = create_cam_dir(cam_output_dir(config))
    assert out == tmp_path / "run" / "gradcam" / "genimage_baseline_cam_val_G"
    (out / "selection.csv").write_text("old", encoding="utf-8")
    with pytest.raises(OutputExistsError):
        create_cam_dir(cam_output_dir(config))
    with pytest.raises(OutputExistsError):
        ensure_cam_dir_absent(cam_output_dir(config))
    assert (out / "selection.csv").read_text(encoding="utf-8") == "old"
