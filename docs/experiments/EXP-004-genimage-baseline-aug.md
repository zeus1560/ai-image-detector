# EXP-004: GenImage 베이스라인·JPEG 압축 증강 학습과 v1 평가

- 날짜: 2026-12-03
- 작성자: 안승주
- 커밋:
  - 학습 전 확인: 809b578
  - 베이스라인·증강 설정: 740a825 (config: GenImage 베이스라인·증강 설정)
  - 평가 설정: 727d02e
  - 본 학습 run: (미확인) — 학습 후 config.json의 git_commit에서 옮김

## 가설
GenImage(SD v1.4 학습)로 베이스라인과 JPEG 압축 증강 모델을 학습하고, v1 manifest(original)로 평가한다.
이 기록은 압축 전(original) 성능과 생성기별 일반화를 본다. 압축 조건별 비교는 manifest v2(압축본) 후에 채운다.

## 설정
- 데이터: manifest v1 `genimage_manifest_v1.csv`
  - sha256 ab20e2d2134b7947145156894bf158ab784e468935e99a69b2e1a1294754d53f, 11,452행, condition 전부 original
  - zip `genimage_original.zip` (sha256 c9d70d573651944050174d26bd04c89c479955291c42a4107c86f27fee5b5738, 11,452개)
  - train real 3,481 / sd14 3,481, val real 745 / sd14 745, test real 750 + sd14·sd15·wukong 각 750
  - 흑백 가짜: train 122, val 23, test 73 / 흑백 실제: test 25
- 학습 전 확인 (2026-12-03, T4, 커밋 809b578)
  - C1 통과: 전부 512×512 jpg, 256 미만 0행
  - C2 통과: 크롭 좌표 8의 배수, 256×256
  - manifest 읽기·검사 1회 (SPEC-02 보완 5 B)
  - train·val 가짜는 sd14뿐 (SPEC-02 보완 4 C5)
- epochs 결정 (SPEC-02 보완 7): 측정 run `genimage_epoch_timing`의 epoch_seconds 90.1초 → epochs 20. 측정 run의 지표는 결과로 쓰지 않는다
- 모델: ResNet-50 (ImageNet 사전학습), crop 256
- 설정 파일
  - 베이스라인: `src/model/configs/genimage_baseline.json`
  - 증강: `src/model/configs/genimage_aug.json` (augment jpeg_prob 0.5, 품질 30~95)
  - 평가: `genimage_baseline_eval_val.json`, `genimage_baseline_eval_test.json`, `genimage_aug_eval_val.json`, `genimage_aug_eval_test.json`
- 하이퍼파라미터: epochs 20, batch size 32, lr 1e-4, weight decay 0, seed 42, train_generators [sd14]
- 실행 환경: Colab T4 GPU

## 결과
실제 실행 로그에서 가져온 수치만 적는다. 실행하지 않은 값은 (미확인).
"—"는 그 조건에 해당 클래스가 없어 정의되지 않는 지표다.

### 학습

| 항목 | 베이스라인 | 증강 |
| --- | --- | --- |
| best epoch | (미확인) | (미확인) |
| best val_loss | (미확인) | (미확인) |
| 학습 시간 | (미확인) | (미확인) |

### test 평가

| 조건 | 모델 | 정확도 | 실제 사진 오탐률 | 생성 이미지 미탐률 | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| original (gray == False) | 베이스라인 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| original (gray == False) | 증강 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| gray_real (흑백 실제 25) | 베이스라인 | (미확인) | (미확인) | — | — | — |
| gray_real (흑백 실제 25) | 증강 | (미확인) | (미확인) | — | — | — |
| 가짜 흑백 (73) | 베이스라인 | — | — | (미확인) | — | — |
| 가짜 흑백 (73) | 증강 | — | — | (미확인) | — | — |
| sd14 (real 750 + sd14 750) | 베이스라인 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| sd14 (real 750 + sd14 750) | 증강 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| sd15 (real 750 + sd15 750) | 베이스라인 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| sd15 (real 750 + sd15 750) | 증강 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| wukong (real 750 + wukong 750) | 베이스라인 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| wukong (real 750 + wukong 750) | 증강 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| 압축 조건 | 베이스라인 | v2 후 | v2 후 | v2 후 | v2 후 | v2 후 |
| 압축 조건 | 증강 | v2 후 | v2 후 | v2 후 | v2 후 | v2 후 |

### val 평가 (참고, 튜닝용)

| 조건 | 모델 | 정확도 | 실제 사진 오탐률 | 생성 이미지 미탐률 | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| original (gray == False) | 베이스라인 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |
| original (gray == False) | 증강 | (미확인) | (미확인) | (미확인) | (미확인) | (미확인) |

- 결과 폴더 (Drive): `ai-image-detector-runs/genimage_baseline/`, `ai-image-detector-runs/genimage_aug/`
- 그래프·이미지: `results/EXP-004/` (미확인)

## 알려진 한계
- **단일 seed.** seed 42 한 번만 돌린다. 같은 설정에서도 epoch 1 val_loss가 측정 run 0.117, 본 run 0.201로 달랐다 (GPU 비결정성). 두 모델의 작은 차이는 seed 변동 안에 있을 수 있다.
- **흑백 분포 불균형.** train·val의 흑백(저채도) 이미지는 가짜뿐이다 (가짜 흑백 train 122, val 23). 흑백 실제는 test 25장에만 있다. 모델이 "흑백 = 가짜"를 배웠을 수 있어 gray_real 행을 따로 본다.
- **크롭 격자와 4:2:0 색 격자 불일치** (SPEC-04 미해결 2). 학습 크롭 좌표는 8의 배수지만 4:2:0 크로마 블록은 16×16이라, 증강 JPEG의 색 블록 경계와 원본 격자가 어긋날 수 있다.

## 해석
(미확인) 결과가 나온 뒤 작성한다.

## 다음 할 일
- 본 학습 2개(베이스라인·증강) 결과를 로그에서 옮겨 적는다
- val·test 평가 4개를 실행하고 표를 채운다
- manifest v2(압축본) 후 압축 조건 행을 채운다
