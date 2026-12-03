# 카톡으로 받은 사진도 판별하는 AI 생성 이미지 판별기

> 강남대학교 컴퓨터비전 미니 프로젝트 | 안승주(모델) · 이상진(데이터)

AI 생성 이미지 판별 모델은 원본 이미지에서는 잘 맞히지만, 카카오톡·SNS로 전송되며 압축된 이미지에서는 성능이 떨어질 수 있습니다. 이 프로젝트는 **JPEG 압축으로 기존 판별 모델의 성능이 얼마나 떨어지는지 측정하고, 압축 증강 학습으로 얼마나 회복되는지** 확인합니다.

## 핵심 결과

SD v1.4 test (실제 725장 + 가짜 728장, 흑백 제외), 판정 기준 0.5. 근거: [EXP-004](docs/experiments/EXP-004-genimage-baseline-aug.md)

| 조건 | 기존 모델 정확도 | 압축 증강 모델 정확도 |
| --- | --- | --- |
| 원본 | 99.45% | 98.14% |
| JPEG 품질 90 | 91.60% | 98.14% |
| JPEG 품질 75 | 65.73% | 97.59% |
| JPEG 품질 50 | 52.99% | 96.83% |
| JPEG 품질 30 | 51.20% | 94.63% |

> JPEG 품질 30으로 압축하면 기존 모델의 정확도가 99.45%에서 51.20%로 48.25%p 떨어지고, 압축 증강 모델은 94.63%까지 회복합니다.

- **대가:** 압축하지 않은 원본에서 실제 사진을 AI로 잘못 판정하는 비율(실제 사진 오탐률)이 0.97%(7/725)에서 2.76%(20/725)로 올랐습니다.
- **학습에 없던 생성기 (JPEG 품질 30):** SD v1.5는 51.63% → 94.05%, Wukong은 51.10% → 90.72%입니다.
- **실제 카톡 전송본 (카톡 '일반' 화질, 512×512 유지, 실제 100 + 가짜 100장):** 두 모델 모두 98.5%로, 장수가 적어 두 모델의 차이는 말할 수 없습니다.

## 무엇을 했나

| 구분 | 내용 | 스펙 |
| --- | --- | --- |
| 데이터 정리 | manifest(데이터 목록)와 split 누수 검사: 같은 원본(origin_id)이 train·val·test에 섞이면 학습을 멈춤 | [SPEC-01a](docs/spec/SPEC-01a-manifest-loader.md), [데이터 계약](docs/spec/data-contract.md) |
| 포맷 편향 제거 | 실제·생성 이미지를 모두 512×512 중앙 크롭, JPEG 품질 96으로 맞춤 (파일 형식 차이로 맞히는 지름길 차단) | [DECISIONS](DECISIONS.md) |
| 기존 모델 (베이스라인) | ResNet-50(ImageNet 사전학습) 미세조정, 리사이즈 없이 256 크롭(시작 좌표 8의 배수) | [SPEC-02](docs/spec/SPEC-02-baseline-training.md) |
| 압축 증강 학습 | 학습 중 50% 확률로 JPEG 품질 30~95 재압축 후 크롭. 그 밖의 설정은 베이스라인과 같음 | [SPEC-04](docs/spec/SPEC-04-compression-augment.md) |
| 조건별 평가 | 원본 / JPEG 90·75·50·30 / 교차 생성기 / 카톡 전송본 / 흑백 실제 사진을 따로 보고 | [SPEC-03](docs/spec/SPEC-03-condition-eval.md) |
| Grad-CAM | 모델이 가짜 쪽 근거를 찾은 위치 시각화 (판단 이유의 증명은 아님) | [SPEC-05](docs/spec/SPEC-05-gradcam.md) |
| Gradio 데모 | 사진 여러 장을 올리면 두 모델의 판정과 히트맵을 나란히 표시 | [SPEC-06](docs/spec/SPEC-06-gradio-demo.md) |

하이퍼파라미터 탐색은 하지 않았습니다 (Adam, lr 1e-4, batch 32, seed 42). epochs(20)는 1 epoch 시간 측정으로 정했고, 체크포인트는 val loss가 가장 작은 epoch(17)를 썼습니다.

## 데이터셋

| 데이터셋 | 내용 | 용도 |
| --- | --- | --- |
| [GenImage](https://github.com/GenImage-Dataset/GenImage) 하위 세트 | 실제: ImageNet 사진 / 생성: SD v1.4(학습에 사용), SD v1.5·Wukong(학습에 쓰지 않고 평가에만 사용) | 본 실험 |
| 자체 압축본 | 위 val·test 이미지를 JPEG 품질 90·75·50·30으로 다시 압축 | 압축 조건 평가 |
| 실제 카톡 전송본 | test 이미지 200장(실제 100, 가짜 100)을 카톡 '일반' 화질로 실제 전송한 것 | 실제 전송 조건 확인 (test 전용) |
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 32×32 실제·생성 이미지 | 학습 코드 동작 확인용 (발표 수치로 쓰지 않음) |

- 분할은 70/15/15이고, test는 학습·튜닝에 쓰지 않았습니다.
- 이미지와 모델 가중치는 용량 때문에 Google Drive에 두고 GitHub에는 올리지 않습니다. 데이터 목록(manifest)의 형식은 [데이터 계약](docs/spec/data-contract.md)에 있습니다. 자체 압축본·카톡 전송본이 필요하면 팀에 요청해 주세요.

## 평가 방법

- **지표:** 정확도, 실제 사진 오탐률(실제 → AI로 잘못 판정), 생성 이미지 미탐률(AI → 실제로 잘못 판정), ROC-AUC. 정확도에는 95% Wilson 구간을 함께 적습니다.
- 서비스에서는 실제 사진을 AI로 모는 오탐이 가장 치명적이라, 오탐률을 항상 따로 보고합니다.
- 판정 기준 0.5는 test 결과를 보고 바꾸지 않았습니다.

## 데모 실행

`notebooks/run_model.ipynb`의 맨 아래 "Gradio 데모 (SPEC-06)" 절을 Colab CPU 런타임에서 실행합니다 (D1 준비 → D3 실행, 모델 가중치는 Drive 필요). 출력되는 `gradio.live` 링크로 접속합니다.

## 한계

- 모델은 사진 중앙 256×256만 봅니다. 휴대폰 원본처럼 큰 사진은 학습 때와 스케일이 달라 성능을 확인하지 않았습니다.
- 카톡은 '일반' 화질·512 조건 하나만 확인했습니다.
- 흑백 실제 사진은 학습에 없어 근거가 부족합니다 (test 25장 중 증강 모델 오탐 4장).
- seed 하나로 한 번만 학습했습니다.
- 처음 계획한 신뢰도 3단계, 메타데이터 확인, 리사이즈 증강, 최신 생성 모델 테스트는 하지 않았습니다.

## 문서

- [CLAUDE.md](CLAUDE.md): 규칙, 담당, 일정
- [DECISIONS.md](DECISIONS.md): 결정 기록
- [docs/spec/](docs/spec/): 데이터 계약과 기능별 스펙
- [docs/experiments/](docs/experiments/): 실험 기록 (EXP-001~005)

## 참고

- CNNDetection (Wang et al., CVPR 2020): ResNet-50 기반 생성 이미지 판별 [GitHub](https://github.com/PeterWang512/CNNDetection)
- UnbiasedGenImage: GenImage의 포맷·크기 편향 분석 [GitHub](https://github.com/gendetection/UnbiasedGenImage)
