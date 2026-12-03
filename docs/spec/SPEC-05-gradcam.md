# SPEC-05: Grad-CAM 시각화

- 상태: 구현 완료 (선택: pytorch-grad-cam 비교는 하지 않음)
- 담당: 안승주
- 관련 결정·실험: CLAUDE.md 우선순위("가능하면")·일정(13주차), DECISIONS.md "분할과 저장", "CIFAKE의 역할", "로컬 개발 환경", SPEC-02 1·2절, SPEC-03 출력·처리 방식 5·6·보완 2, SPEC-04 처리 방식 6, EXP-001, EXP-002

## 목적
핵심 문장 "압축하면 기존 판별 모델 성능이 X 떨어지고, 우리 방법으로 Y까지 회복한다"의 X·Y를 정성적으로 보충한다.
- 같은 사진의 원본과 압축본(jpeg90~30)에서 모델이 가짜 근거를 찾는 위치·세기가 어떻게 바뀌는지 보인다.
- 베이스라인과 증강 모델이 같은 사진에서 근거를 어떻게 다르게 찾는지 보인다.
- 정답·오탐·미탐 사례의 근거 위치를 보인다.
- SPEC-06 데모의 근거 표시 기능의 바탕이 된다.

이 스펙은 X·Y 같은 수치를 만들지 않는다. 히트맵은 "모델이 어디서 가짜 쪽 근거를 찾았나"의 근사이며, 판단 이유의 증명이 아니다.

## 입력
1. 설정 파일 (JSON, `src/model/configs/`): 실행 하나에 파일 하나
   - 예: `cifake_baseline_cam_val_G.json`, `genimage_baseline_cam_val_P.json`
   - 필수 키: cam_name, run_dir, checkpoint("best" 또는 "last"), manifest_path, data_root, split, source, set("G" 또는 "P"), seed, k
   - 세트 G 필수 키: predictions_path (같은 run_dir·체크포인트·split의 SPEC-03 평가 폴더 predictions.csv)
   - 세트 P 필수 키: conditions (변형 조건 목록. 기본 ["jpeg90", "jpeg75", "jpeg50", "jpeg30"])
   - 선택 키: train_manifest_path (SPEC-03 처리 방식 5와 같음)
   - split은 "val" 또는 "test"만 허용한다. "train"이면 에러.
   - split이 test면 checkpoint는 best만 허용한다 (SPEC-03 입력 1과 같은 이유).
   - conditions에 original, resize50, kakao, sns_sim이 있으면 에러 (처리 방식 2의 쌍 정렬 조건).
   - 모델 이름과 crop_size는 설정에 쓰지 않고 `run_dir/config.json`에서 읽는다 (SPEC-03과 같음).
2. 체크포인트: `run_dir/best.pt` 또는 `last.pt`
3. manifest와 data_root: SPEC-01a의 ManifestDataset으로 읽는다. 지정한 split의 이미지 파일만 연다.

## 출력
1. 코드
   - `src/model/cam_select.py`: 세트 G·P 선정, selection.csv 읽기·쓰기 (torch를 import하지 않음)
   - `src/model/cam_overlay.py`: 지도 업샘플, 원본 좌표에 배치, 정규화, 두 실행 비교용 입력 검사 (numpy만 사용, torch를 import하지 않음)
   - `src/model/gradcam.py`: hook으로 Grad-CAM 계산, 실행 순서, 그림 저장 (torch·matplotlib 필요, Colab 실행)
   - `src/model/configs/*_cam_*.json`
   - `notebooks/run_model.ipynb`에 Grad-CAM 실행 칸, 모델 비교 그림 칸
2. 실행 결과 (`run_dir/gradcam/{cam_name}/`, Drive. GitHub에 올리지 않음)
   - `cam_config.json`: 설정 + 체크포인트 sha256·epoch + manifest_sha256 + 학습 때 manifest_sha256 + (세트 G) predictions.csv sha256과 그 평가의 eval_name + git 커밋 해시 + torch·torchvision 버전 + 장치 이름
   - `selection.csv`: 선정 결과. 열: set, group, row_index, path, origin_id, label, generator, condition, gray
     (세트 P의 group은 origin_id, 세트 G의 group은 TP / TN / FP / FN)
   - `cam_stats.csv`: 이미지 한 장에 한 행. 열: row_index, group, logit, score, pred, csv_logit(세트 G만), pred_mismatch(세트 G만), cam_max, cam_mean, map_h, map_w, seconds
   - `maps.npz`: row_index별 원시 지도 (map_h × map_w, 정규화 전)
   - `images/`: 세트 G는 그룹별 그림 한 장, 세트 P는 origin_id별 그림 한 장
   - `cam_log.txt`: 화면 출력 전체
3. 실험 기록: `docs/experiments/EXP-00N-*.md`

## 처리 방식

### 1. 실행 순서 (gradcam.py)
1. 설정과 `run_dir/config.json`을 읽는다.
2. `run_dir/gradcam/{cam_name}/`이 이미 있으면 에러를 내고 멈춘다.
3. ManifestDataset을 한 번 만든다 (split 겹침 검사 포함). manifest 버전 확인은 SPEC-03 처리 방식 5의 함수(eval_config.check_manifest_version)를 그대로 쓴다.
4. 세트 G면 predictions_path 폴더의 eval_config.json을 읽어 아래가 하나라도 다르면 에러를 낸다 (키가 없어도 에러).
   - checkpoint_sha256, split, source: 다른 모델·다른 split의 예측으로 그룹을 나누는 것을 막기 위함
   - manifest_sha256: predictions.csv의 row_index는 평가 때 manifest의 행 번호이므로, manifest가 바뀌면 다른 이미지를 가리킨다
   - 추가로, 선정된 행마다 manifest의 path와 predictions.csv의 path가 같은지 확인한다 (다르면 에러, row_index와 두 path 출력)
5. 선정(2절) → selection.csv 저장. 이후 단계는 selection.csv만 읽는다. 히트맵을 본 뒤 선정을 바꿀 수 없게 하기 위함이다.
6. 선정된 행마다 이미지를 열어 평가 크롭(SPEC-02 1절 eval_crop) → ToTensor → Normalize(ImageNet 값). 리사이즈하지 않는다.
7. Grad-CAM 계산(3절), cam_stats.csv·maps.npz 저장, 그림 저장(4절).

### 2. 선정 규칙 (cam_select.py)
공통
- 그룹마다 난수 생성기를 `numpy.random.default_rng([seed, 그룹 번호])`로 새로 만든다. 한 그룹의 장수가 바뀌어도 다른 그룹의 선정이 바뀌지 않게 하기 위함이다.
- 그룹 안 행을 row_index 오름차순으로 정렬한 뒤 `choice(n, size=min(k, n), replace=False)`로 고르고, 고른 행을 row_index 순으로 저장한다.
- n < k면 전부 고르고 그룹 이름과 n을 로그에 출력한다.
- gray == True 행은 고르지 않는다 (SPEC-03 보완 2의 대표 지표와 같은 기준).

세트 G (오류 그룹, 모델별)
- predictions.csv에서 source가 일치하고 condition == original, gray == False인 행을 쓴다.
- 가짜 행은 run_dir/config.json에 train_generators가 있으면 그 생성기만 쓴다. 없으면(CIFAKE) 모두 쓴다. 실제 행은 모두 쓴다.
- 그룹 번호와 정의: 0 TP(label 1, pred 1), 1 TN(0, 0), 2 FP(0, 1, 오탐), 3 FN(1, 0, 미탐)
- k 기본 8

세트 P (같은 사진의 조건별 쌍, 모델과 무관)
- manifest에서 split, source가 일치하고 condition == original, gray == False인 행을 쓴다. predictions.csv를 입력으로 받지 않는다.
- (label, generator)별로 그룹을 나눈다. 가짜는 train_generators가 있으면 그 생성기만 쓴다. 그룹 번호는 (label, generator) 이름순.
- 각 그룹에서 origin_id k개를 고르고, 그 origin_id의 conditions 행을 함께 묶는다.
- origin_id마다 original과 conditions의 각 조건이 정확히 한 행씩 있어야 한다. 빠지거나 중복되면 에러 (origin_id와 조건 출력).
- k 기본 4
- resize50·kakao·sns_sim은 원본 중앙 크롭과 같은 영역·배율을 보지 않으므로 쌍에 넣지 않는다.
- 모델과 무관한 선정이므로, 같은 selection.csv를 베이스라인과 증강 모델에 그대로 쓴다 (5절).

### 3. Grad-CAM 계산 (gradcam.py)
- 구현은 직접 작성한다 (forward hook으로 활성값, backward hook으로 기울기). pytorch-grad-cam은 내부에서 이미지별로 정규화해 원시 크기를 잃으므로 쓰지 않는다.
- 대상 층: `model.layer4` 출력 (마지막 Bottleneck). 바꾸려면 이 스펙부터 고친다.
- 대상 출력: fake 로짓(모델 출력 그대로). 예측과 상관없이 항상 같은 방향이다.
  원본과 jpeg30에서 예측이 뒤집혀도 같은 기준의 지도를 비교하기 위함이다.
- A = layer4 활성값 (C × h × w), G = 로짓의 A에 대한 기울기, 채널 가중치 w_c = G_c의 h·w 평균, 원시 지도 = ReLU(Σ_c w_c A_c)
- model.eval()로 실행한다. 한 장씩 처리한다.
- 로짓 재계산 확인 (세트 G): 이번 실행의 로짓과 predictions.csv의 로짓 차이를 cam_stats.csv(csv_logit)에 남기고, 최대 절대 차이와 pred가 다른 행 수를 로그에 출력한다.
  pred가 다른 행은 pred_mismatch = True로 표시하고 그룹은 predictions.csv 기준을 유지한다 (장치·배치 차이로 인한 수치 차이).
- 지도 크기가 1×1이면(CIFAKE) 로그에 "지도 1×1: 위치 정보 없음, 해석하지 않음"을 출력한다.

### 4. 척도와 그림 (cam_overlay.py, gradcam.py)
- 업샘플: h × w 지도를 crop_size × crop_size로 nearest(칸을 같은 크기 블록으로 늘림)로 늘린다. 8×8 해상도임을 그림에서 숨기지 않기 위함이다.
- 배치: 원본 이미지 위의 평가 크롭 상자(eval_crop_origin 좌표)에만 지도를 놓고 상자 테두리를 그린다. 상자 밖은 모델이 보지 않은 영역이다. crop_size가 null이면 이미지 전체.
- 정규화: ReLU 뒤라 최소가 0이므로 최대값으로만 나눈다.
  - 세트 G: 이미지마다 자기 최대값으로 나눈다.
  - 세트 P: 같은 origin_id·같은 모델의 한 줄(original + conditions)이 그 줄의 최대값을 공통으로 쓴다. 압축으로 근거가 약해지는 것이 그림에 보이게 하기 위함이다.
  - 최대값이 0이면 지도를 전부 0으로 두고 그림에 "근거 없음"을 표시한다.
  - 원시 cam_max, cam_mean은 정규화와 상관없이 항상 cam_stats.csv에 남긴다.
- 그림 칸 제목: row_index(또는 condition), label, pred, score, cam_max
- 색 지도는 고정 하나를 쓰고 색 막대에 척도(이미지별 / 줄 공통)를 적는다.

### 5. 모델 비교 (세트 P, C2)
- 두 실행 폴더의 selection.csv sha256이 같아야 한다. 다르면 에러 (같은 사진을 비교하는지 보장).
- 두 실행의 run_dir/config.json을 SPEC-04의 check_same_setup으로 비교해 통과해야 한다.
- origin_id마다 베이스라인 줄과 증강 모델 줄을 위아래로 놓은 그림을 만든다. 척도는 모델별 줄 공통이고 두 줄의 원시 cam_max를 함께 적는다.

### 6. split과 test 규칙
- 기본은 val이다. 층·k·척도 같은 선택은 val 그림으로만 한다.
- test는 SPEC-04 C의 test 평가가 끝나 두 체크포인트가 확정된 뒤에만, val과 같은 seed·k·규칙으로 실행한다.
- 히트맵을 보고 모델·증강·임계값을 바꾸지 않는다. 바꾸게 되면 그 사실과 이전 그림을 실험 기록에 남긴다.
- 발표 그림은 val 실행에서 고른 그림을 쓸 수 있다. 실험 기록에 실행 폴더와 cam_name을 적는다.

### 7. 재현성과 장치
- 난수는 선정에만 쓴다. seed는 설정과 cam_config.json에 남는다. 기본 seed 0.
- 장치는 evaluate.py와 같게 GPU가 있으면 cuda, 없으면 cpu를 쓰고 cam_config.json과 로그에 남긴다. 장당 시간을 cam_stats.csv와 로그에 남긴다.
  (노트북 준비 칸이 GPU를 요구하므로 CPU 런타임 전용 경로는 만들지 않는다. 선정 장수가 작아 GPU 사용 시간도 짧다)
- GPU 연산의 비트 단위 재현은 요구하지 않는다.

## 완료 기준

### A. 로컬 pytest (CPU, torch 없이)
- [x] 설정: 필수 키 누락 시 에러와 키 이름 출력, split "train" 에러, test + last 에러, set 값 외 에러, conditions에 original·resize50·kakao·sns_sim 포함 시 에러
- [x] 세트 G: 손으로 만든 predictions 표에서 TP·TN·FP·FN 분류가 손 계산과 같고, gray True·condition ≠ original·train_generators 밖 가짜가 빠진다
- [x] 세트 G: 같은 seed로 두 번 부르면 같은 결과이고, 입력 행 순서를 섞어도 같다
- [x] 세트 G: 한 그룹의 행 수를 바꿔도 다른 그룹의 선정이 같다. n < k면 전부 고른다
- [x] 세트 P: 같은 seed면 같은 결과이고, origin_id마다 original과 conditions 행이 하나씩 묶인다
- [x] 세트 P: 변형본이 빠지거나 중복된 origin_id가 있으면 그 origin_id가 담긴 에러가 난다. gray True가 빠진다
- [x] selection.csv를 쓰고 다시 읽으면 값이 같다
- [x] 배치: 8×8 지도에서 (0, 0) 칸만 1이면 512×512 위 x·y 128~159만 1이고 나머지는 0이다. (7, 7) 칸이면 352~383이다
- [x] 배치: crop_size null이면 32×32 전체에 놓인다. 1×1 지도는 전체가 한 값이다
- [x] 정규화: 이미지별·줄 공통 결과가 손 계산과 같고, 줄 공통에서 원시값 비율이 유지된다. 최대값 0이면 전부 0이다
- [x] 모델 비교 입력 검사: selection.csv sha256이 다르면 에러가 난다
- [x] 세트 G 사전 검사: 손으로 만든 eval_config.json에서 checkpoint_sha256·split·source·manifest_sha256이 각각 다르거나 키가 없으면 에러, 모두 같으면 통과
- [x] 세트 G 사전 검사: 선정 행의 manifest path와 predictions.csv path가 다르면 에러
- [x] 출력 폴더가 이미 있으면 에러가 난다
- [x] 기존 테스트가 모두 통과한다

### B. Colab CIFAKE 파이프라인 확인 (cifake_baseline best.pt, val, 세트 G, 수치는 쓰지 않음)
CIFAKE에는 변형본이 없어 세트 P는 B에서 돌리지 않는다. predictions_path는 EXP-002의 val 평가 폴더(cifake_baseline_eval_val)를 쓴다.
그 폴더의 eval_config.json에 4단계의 키가 없으면(예전 실행, 미확인) val 평가를 새 eval_name으로 다시 돌려 그 폴더를 쓰고, 그 사실을 실험 기록에 남긴다.
- [x] 4단계 검사(체크포인트·split·source·manifest 해시, 선정 행 path)가 통과하고, 예전 형식 predictions.csv면 "gray 열 없는 예전 파일" 로그가 나온다
- [x] 끝까지 돌고 selection.csv, cam_stats.csv, maps.npz, 그룹별 그림 4장, cam_config.json이 생긴다
- [x] 로그에 지도 1×1과 "위치 정보 없음, 해석하지 않음"이 나온다
- [x] 선정 행 전부에서 SPEC-05 입력 텐서가 CropWrapper(mode="eval")의 텐서와 최대 차이 0이다
- [x] 재계산 로짓과 predictions.csv 로짓의 최대 절대 차이, pred가 다른 행 수를 기록한다 (값은 로그에서)
- [x] 장치와 장당 시간을 기록한다 (값은 로그에서)
- [x] 같은 cam_name으로 다시 실행하면 에러가 나고 기존 파일이 바뀌지 않는다
- [x] docs/experiments/에 기록을 남긴다 (CIFAKE 그림은 발표 근거로 쓰지 않는다)
- 확인 (2026-11-29, 실행 커밋 cfb4577, Colab CPU 런타임): GPU 할당 불가로 CPU 런타임에서 실행했고, 노트북 셀 2의 GPU 확인 두 줄을 이번 실행에서만 바꿨다(저장하지 않음).
  체크포인트 cifake_baseline best.pt (epoch 2, sha256 b272083b…), predictions는 EXP-002의 cifake_baseline_eval_val (예전 형식, gray 열 없음).
  B1: 평가 기록 확인 통과, 선정 행 path 32행 모두 manifest와 같음, "gray 열 없는 예전 파일" 로그 나옴.
  B2: 선정 32행(TP·TN·FP·FN 각 8), selection.csv·cam_stats.csv·maps.npz·그림 4장·cam_config.json 생성.
  B3: 지도 1×1, "위치 정보 없음, 해석하지 않음" 로그.
  B4: 입력 텐서와 CropWrapper(mode=eval) 텐서의 최대 차이 0 (32장).
  B5: 로짓 재계산 최대 절대 차이 5.72e-06, pred가 다른 행 0개.
  B6: 장치 cpu, 장당 평균 0.0895s, 최대 0.2722s.
  B7: 같은 cam_name 재실행 시 OutputExistsError("Grad-CAM 출력 폴더가 이미 있습니다")로 멈춤. 처리 방식 1의 2단계(manifest 읽기 전)에서 멈추고 로그는 메모리에만 있으므로 기존 파일을 열지 않음.
  B8: docs/experiments/EXP-003-cifake-gradcam-pipeline.md

### C1. Colab GenImage 베이스라인 (SPEC-03 C의 val 평가 후)
- [x] 로그의 지도 크기가 8×8이다 (평가 입력 256 기준. 미해결 1이 512로 정해지면 16×16) — 근거: EXP-005
- [x] val 세트 G·P를 실행하고, 세트 P 그림마다 original과 conditions 조건이 한 줄에 있다 — 근거: EXP-005
- [x] 재계산 로짓 비교와 장당 시간을 기록한다 — 근거: EXP-005
- [ ] (선택) 몇 장에서 pytorch-grad-cam 결과(이미지별 정규화)와 이 구현을 같은 정규화로 맞춰 비교하고 최대 차이를 기록한다
- [x] docs/experiments/에 기록을 남긴다 — 근거: EXP-005

### C2. Colab GenImage 증강 모델 비교 (SPEC-04 C의 val 평가 후)
- [x] C1 세트 P와 같은 selection.csv(sha256 같음)로 증강 모델을 실행한다 — 근거: EXP-005 (sha256 9370b90b…)
- [x] check_same_setup이 통과하고 모델 비교 그림이 생긴다 — 근거: EXP-005 (경고 git_commit 1개, 그림 8장)
- [x] docs/experiments/에 기록을 남긴다 (SPEC-04 전후 비교 기록과 연결) — 근거: EXP-005 (EXP-004와 연결)

A·B가 끝나고 C1·C2만 남으면 상태를 "구현 완료 (GenImage 대기)"로 둔다.

## 테스트 방법
- 로컬 CPU: 손으로 만든 predictions 표와 작은 테스트 manifest로 cam_select.py를, numpy 배열로 만든 지도로 cam_overlay.py를, 임시 JSON으로 설정 검사를 확인한다 (A). gradcam.py는 torch가 필요해 로컬에서 import하지 않는다.
- Colab: SPEC-02 보완 3의 준비 순서(GPU 런타임) 후 Grad-CAM 칸 실행 (B). GenImage는 SPEC-03·04 C의 val 평가 뒤 (C1, C2).

## 알려진 한계
- layer4 지도는 8×8이라 한 칸이 32×32px다. 세밀한 위치를 말할 수 없다.
- 생성 흔적이 이미지 전체에 퍼진 고주파 성분이면 히트맵이 넓게 퍼지거나 물체와 무관하게 나올 수 있다. 이것도 결과로 보고하며, "모델이 여기를 보고 판단했다"고 단정하지 않는다.
- fake 방향만 보므로 실제 쪽 근거는 보이지 않는다 (ReLU로 음수 근거를 버림). 실제를 실제로 맞힌 이미지의 지도는 0에 가까울 수 있다.
- 모델은 중앙 256만 본다. 상자 밖 영역에 대해서는 아무것도 말할 수 없다.
- 쌍 비교는 jpeg 조건만 가능하다. resize50·kakao는 같은 영역·배율이 아니다.
- 선정 장수가 작고 단일 seed다. 정성 자료로만 쓴다.
- CIFAKE는 지도가 1×1이라 위치 정보가 없다.
- 그룹은 평가 실행의 pred 기준이라, 재계산 로짓이 장치·배치 차이로 조금 달라 경계 근처에서 pred가 다를 수 있다 (pred_mismatch로 표시).

## 범위 밖
- layer4 외 층, Grad-CAM++ 등 다른 방법
- 예측 방향(real 쪽) 설명 → SPEC-06에서 검토
- 히트맵 정량 지표 (조건 간 유사도 등)
- 가장 확신한 오답 같은 극단 사례 세트
- resize50·kakao·latest의 시각화, 흑백 실제 오탐 사례 (미해결 6)
- train split 시각화
- 데모 연결 → SPEC-06
- README의 pytorch-grad-cam 문구 수정 (확정 후 맞춤)

## 미해결
1. 테스트 입력 512 전체 여부 (SPEC-02 미해결 10, 회의 안건). 정해지면 입력·지도 크기·크롭 상자 규칙을 고친다
2. 생성기 구성 (SPEC-02 미해결 9, 회의 안건). 교차 생성기 가짜를 세트 G·P에 넣을지
3. 업샘플 방식: nearest / bilinear(관례) (결정: nearest, 처리 방식 4)
4. 기본값 (결정: seed 0, 세트 G k=8, 세트 P k=4). val 그림을 보고 바꾸면 실험 기록에 남긴다
5. 모델 비교 그림 척도: 모델별 줄 공통 + 원시 cam_max 표시 / 두 모델 공통 (결정: 모델별 줄 공통, 처리 방식 5)
6. 흑백 실제 오탐(gray_real FP)을 세트 G에 따로 넣을지 (결정: 범위 밖, 장수가 적음)
7. 발표용 그림(데이터셋 이미지 포함)을 GitHub `results/EXP-00N/`에 올릴지. results/는 공동 폴더이고 "데이터는 GitHub에 올리지 않는다" 규칙과 겹치므로 이상진님께 알린다 (결정: 그림은 Drive, 레포에는 selection.csv·cam_config.json 등만. DECISIONS.md "결과 파일 올리는 범위")

## 확정 후 보완 1 (2026-11-28, 구현 중 결정, 동작 변경 없음)
1. 그림 안 글자는 영어로 쓴다 (Colab 기본 글꼴에 한글이 없음). "근거 없음" → "no evidence". 설명은 발표 자료에서 한글로 붙인다.
2. 모델 비교 출력: `{증강 cam 폴더}/compare_{베이스라인 cam_name}/`. 이미 있으면 에러. 두 실행 폴더 경로와 selection.csv sha256을 compare_info.json에 남긴다. 실행: `gradcam.py --compare 베이스라인폴더 증강폴더`
3. cam_overlay.py는 크롭 좌표를 평가와 같은 규칙으로 얻기 위해 transforms.eval_crop_origin을 쓴다. 따라서 "numpy만 사용"을 "numpy·PIL 사용, torch를 import하지 않음"으로 읽는다.
4. 추가 검사와 기록
   - 설정: k는 1 이상 정수, seed는 정수, conditions가 비어 있거나 중복이면 에러
   - 세트 P: 변형본 누락·중복 검사는 고른 origin_id가 아니라 후보 origin_id 전체에 대해 한다 (seed에 따라 에러 여부가 바뀌지 않게). 변형본 행은 origin_id·condition으로만 찾고 gray로 거르지 않는다 (SPEC-01a 미해결 4와 무관하게 동작)
   - cam_config.json에 target_layer, device를 함께 남긴다
   - 입력 텐서와 CropWrapper(eval) 텐서의 최대 차이(B4)를 실행할 때마다 로그에 남긴다
5. GenImage용 설정 파일은 run 폴더 이름이 정해진 뒤 만든다.
