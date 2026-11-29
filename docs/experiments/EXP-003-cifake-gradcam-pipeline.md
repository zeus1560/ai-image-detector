# EXP-003: CIFAKE Grad-CAM 파이프라인 확인 (SPEC-05 B)

- 날짜: 2026-11-29
- 작성자: 안승주
- 커밋: https://github.com/zeus1560/ai-image-detector/commit/cfb4577c0b56c97d341c7173f0c9f46b498229f3

## 가설
SPEC-05 Grad-CAM 파이프라인(선정 → 계산 → 그림)이 실제 ResNet-50 체크포인트로 끝까지 동작하고, Grad-CAM 입력이 평가 입력과 같다.
CIFAKE는 32×32 입력이라 layer4 지도가 1×1이므로 위치 해석은 하지 않는다. 이 실험의 그림은 발표 근거로 쓰지 않는다 (DECISIONS "CIFAKE의 역할").

## 설정
- 데이터: cifake, split val, condition original, gray == False (CIFAKE manifest에 gray 열 없음 → 전부 False)
- 모델: cifake_baseline best.pt (EXP-001, epoch 2, sha256 b272083b6c6f94dbc34eb6a39a27926deee9ea17d9fdb36b497e9c7f8d0bd27e)
- 그룹 기준: EXP-002 val 평가 cifake_baseline_eval_val의 predictions.csv (sha256 99599991…, 예전 형식)
- 선정: 세트 G, seed 0, k 8 (설정 src/model/configs/cifake_baseline_cam_val_G.json)
- 대상: layer4, fake 로짓 방향
- 실행 환경: Colab CPU 런타임 (GPU 할당 불가). 노트북 셀 2의 GPU 확인 두 줄을 이번 실행에서만 바꿈(저장하지 않음). torch 2.14.1+cpu, torchvision 0.29.1+cpu, Pillow 11.3.0, libjpeg 6.2
- 결과 폴더 (Drive): ai-image-detector-runs/cifake_baseline/gradcam/cifake_baseline_cam_val_G/

## 결과
실행 로그(cam_log.txt)와 cam_stats.csv에서 가져온 값이다.

| 확인 항목 | 결과 |
| --- | --- |
| 선정 | TP 8, TN 8, FP 8, FN 8 (합계 32) |
| 사전 검사 | 평가 기록 확인 통과, 선정 행 path 32행 모두 manifest와 같음, manifest는 학습 때와 같은 해시 |
| 지도 크기 | 1×1 (32장 모두) |
| 입력 텐서 vs CropWrapper(eval) | 최대 차이 0 (32장) |
| 로짓 재계산 vs predictions.csv | 최대 절대 차이 5.72e-06, pred가 다른 행 0개 (평가는 GPU, 이번 실행은 CPU) |
| cam_max = 0인 이미지 | 16장 (TN 8 + FN 8, 그림에 no evidence 표시) |
| 장당 시간 (CPU) | 평균 0.0895s, 최대 0.2722s (최대는 첫 장) |
| 같은 cam_name 재실행 | OutputExistsError로 멈춤 |

- 그림: Drive 결과 폴더의 images/ (TP.png, FP.png, TN.png, FN.png). 지도가 1×1이라 TP·FP는 칸마다 이미지 전체가 한 가지 빨간색(이미지별 정규화로 1)이고, TN·FN은 전체가 남색(0)에 "no evidence (cam max = 0)"가 표시된다. 칸 제목의 row·label·pred·score·cam_max는 cam_stats.csv와 같다.
- cam_max와 로짓의 관계 (cam_stats.csv): 로짓이 양수인 16행은 모두 cam_max = logit − 0.013121 (반올림 차이 1e-6 이내).
  예: 10896은 3.588288 − 3.575167, 12186은 13.269532 − 13.256411, 72962는 0.037944 − 0.024822 (0.013122). 로짓이 음수인 16행은 cam_max = 0.

## 해석
- 파이프라인은 선정부터 그림까지 끝까지 동작했고, Grad-CAM 입력은 평가 입력과 같다 (텐서 차이 0, 로짓 차이 1e-5 미만).
- 지도가 1×1이면 평균 풀링이 그대로 통과하므로 채널 가중치가 fc 가중치와 같아지고, 이론상 Grad-CAM = ReLU(로짓 − fc 편향)이다.
  관찰된 일정한 차이 0.013121은 이 식과 맞으며, hook 구현이 실제 ResNet-50에서 맞게 동작한다는 근거로 본다.
  0.013121이 실제 fc.bias 값인지는 체크포인트에서 직접 읽어 보지 않았다 (미확인).
- TN·FN의 지도가 0인 것은 fake 방향만 보고 ReLU로 음수 근거를 버리기 때문이다 (SPEC-05 알려진 한계). 오류가 아니다.
- CIFAKE 지도에는 위치 정보가 없으므로 이 그림으로 모델의 판단 근거를 말하지 않는다.

## 다음 할 일
- (선택) best.pt의 fc.bias를 읽어 0.013121과 맞는지 확인하고 이 기록에 덧붙인다
- GenImage 준비 후 SPEC-05 C1 (val 세트 G·P, 지도 8×8)
