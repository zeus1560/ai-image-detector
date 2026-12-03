# EXP-005: GenImage 베이스라인·증강 모델 Grad-CAM 세트 G (val)

- 날짜: 2026-12-03
- 작성자: 안승주
- 커밋: https://github.com/zeus1560/ai-image-detector/commit/a5c269ab0d16f14f4b12bfc9b28cc1a411850a55

## 가설
GenImage 베이스라인과 JPEG 압축 증강 모델(EXP-004)이 val의 정답·오탐·미탐 사례에서 가짜 근거를 어디서, 얼마나 세게 찾는지 세트 G로 본다 (SPEC-05 C1 일부).
세트 P(같은 사진의 압축 조건별 쌍)와 모델 비교(C2)는 manifest v2(압축본) 후에 한다.
히트맵은 "모델이 어디서 가짜 쪽 근거를 찾았나"의 근사이며 판단 이유의 증명이 아니다. 이 기록은 정성 자료다.

## 설정
- 데이터: genimage, split val, condition original, gray == False (manifest v1 `genimage_manifest_v1.csv`)
- 모델: EXP-004의 genimage_baseline, genimage_aug의 best.pt
- 그룹 기준: 각 run의 val 평가 predictions.csv (genimage_baseline_eval_val, genimage_aug_eval_val)
- 설정 파일: `src/model/configs/genimage_baseline_cam_val_G.json`, `src/model/configs/genimage_aug_cam_val_G.json`
- 선정: 세트 G, seed 0, k 8
- 대상: layer4, fake 로짓 방향
- 실행 환경: 2026-12-03, Colab CPU, 커밋 a5c269a, torch 2.14.1+cpu, Pillow 11.3.0
- 결과 폴더 (Drive): 각 run_dir의 `gradcam/{cam_name}/`

## 결과
실행 로그(cam_log.txt)와 cam_stats.csv에서 가져온 값이다.

### 공통 확인
| 확인 항목 | 결과 |
| --- | --- |
| 지도 크기 | 8×8 |
| 입력 텐서 vs CropWrapper(eval) | 차이 0 |

### 모델별
| 항목 | 베이스라인 | 증강 |
| --- | --- | --- |
| 선정 | 24행 (TP 8, TN 8, FP 8, FN 0) | 27행 (TP 8, TN 8, FP 8, FN 3) |
| FN 비고 | val 미탐 0장 | val 미탐 전부 (3장) |
| 로짓 재계산 최대 차이 | 9.54e-06 | 1.53e-05 |
| pred가 다른 행 | 0 | 0 |
| 장당 시간 (CPU) | 평균 0.5697s, 최대 0.8445s | 평균 0.5714s, 최대 1.0159s |
| cam_max = 0 | 5장 (모두 TN) | 4장 (모두 TN) |

### cam_max 범위 (그룹별)
| 그룹 | 베이스라인 | 증강 |
| --- | --- | --- |
| TP | 0.334 ~ 0.825 | 0.306 ~ 0.648 |
| FP | 0.112 ~ 0.222 | 0.053 ~ 0.344 |
| TN | 0 ~ 0.0635 | 0 ~ 0.228 |
| FN | (해당 없음, 0장) | 0.057 ~ 0.227 |

- 증강 모델 FN 3장 점수: row 5514 0.137, 9404 0.455, 9510 0.450

### 두 모델 선정에 모두 들어간 사진 (cam_max, 베이스라인 → 증강)
선정 규칙(seed 0, 그룹별 난수)으로 같은 그룹에서 우연히 겹친 사진이다. 의도한 쌍 비교가 아니다.

| 그룹 | row | 베이스라인 | 증강 |
| --- | --- | --- | --- |
| TP | 5020 | 0.825 | 0.648 |
| TP | 5121 | 0.685 | 0.571 |
| TP | 5288 | 0.670 | 0.467 |
| TP | 6239 | 0.334 | 0.413 |
| TP | 6377 | 0.632 | 0.422 |
| FP | 2984 | 0.222 | 0.129 |
| FP | 4419 | 0.112 | 0.063 |

- 그림: Drive의 각 run_dir/gradcam/{cam_name}/images. 데이터셋 이미지가 들어 있어 레포 `results/`에 올리지 않는다 (DECISIONS "결과 파일 올리는 범위").

## 해석
아래는 그림을 보고 적은 관찰이며 가설 수준이다.

- 그림의 색은 사진마다 최대값을 1로 맞춘 것(세트 G 이미지별 정규화)이라, 사진끼리 세기 비교는 cam_max로만 한다.
- TN은 대부분 가짜 근거가 없다. fake 로짓 방향 지도라서 확신 있는 실제 판정은 지도가 비어 있다 (SPEC-05 알려진 한계와 같음).
- FP는 반복 잔무늬(니트, 망사, 표범 무늬)나 3D 렌더링·제품 사진처럼 매끈한 사진이 많다. 2984(모래시계)와 4419(망사)는 두 모델 모두 오탐했다.
- 겹친 7장 중 6장에서 증강 모델의 cam_max가 작다. 증강 모델 로짓이 대체로 작은 것과 같은 방향이며, 증강 모델이 다른 곳을 본다는 근거는 아니다.
- TP 7521(베이스라인)은 머그 글자가 "COFFEE MUKE"로 깨진, 눈으로도 보이는 생성 흔적이다.

### 한계
- 그룹당 8장 이하, 단일 seed
- 지도 8×8 (한 칸 32px)이라 세밀한 위치를 말할 수 없다
- fake 방향만 보므로 실제 쪽 근거는 보이지 않는다

## 다음 할 일
- manifest v2(압축본) 후 val 세트 P 실행 (SPEC-05 C1)
- 같은 selection.csv로 증강 모델 세트 P 실행과 모델 비교 그림 (SPEC-05 C2)
