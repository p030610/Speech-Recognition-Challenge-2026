# Hellcat — Invariant Speaker Attribution Challenge 참가 기록

대상: https://github.com/coldbay/speaker-invariance-challenge (커밋 `8cdc650`, 2026-11-04)
작성: 2026-12-10 (시각은 모두 한국 시간)

## 1. 결과 요약

주최 측 채점기(`speaker_project/evaluate_submission.py`, 수정 없음)로 채점한 값입니다.

### Held-out (Main 70발화, Hard 175발화)

| 방법 | Main 불변 정답률 | Main 변경 수 | 발화 쌍 | Hard 불변 정답률 | Hard 변경 수 |
|---|---:|---:|---:|---:|---:|
| **Hellcat timing (주 제출)** | 97.1% (68/70) | 0 | 6/6 | **91.4% (160/175)** | 0 |
| Hellcat acoustic (보조, 구간 시각 구조 미사용) | **98.6% (69/70)** | 0 | 6/6 | 64.0% (112/175) | 0 |
| MOSS + 임베딩 재연결·확인 (주최 측 제안) | 98.6% (69/70) | 0 | 6/6 | 62.9% (110/175) | 14 |
| WeSpeaker ResNet34-LM (주최 측) | 97.1% (68/70) | 0 | 5/6 | 64.6% (113/175) | 0 |
| MOSS-Transcribe-Diarize (주최 측) | 67.1% (47/70) | 23 | 3–5/6 | 36.0% (63/175) | 81 |

Hard 세부 유형 (맞힌 수 / 전체):

| 방법 | 가벼운 겹침 (23) | 심한 겹침 (91) | 짧고 깨끗 (17) | 짧고 겹침 (44) |
|---|---:|---:|---:|---:|
| Hellcat timing | 22 | 85 | 16 | 37 |
| Hellcat acoustic | 22 | 56 | 16 | 18 |
| MOSS + 재연결·확인 | 21 | 56 | 17 | 16 |
| WeSpeaker ResNet34-LM | 20 | 60 | 15 | 18 |

있는 그대로 읽으면:

- **Hard**: 주 제출은 160/175로, 표에서 가장 높던 WeSpeaker(113/175)보다 47발화 많습니다.
- **Main**: 주 제출은 68/70으로 WeSpeaker와 같고, 표 1위(69/70)보다 **1발화 적습니다.** 보조 제출은 69/70으로 표 1위와 같습니다.
- **한 제출로 두 열을 모두 이기지는 못했습니다.** 보조 제출은 Hard가 112/175로 WeSpeaker(113)보다 1발화 적습니다. 즉 모델 여러 개를 섞은 것만으로는 held-out에서 이득이 없었고, Hard 이득은 전부 구간 시각 구조에서 나왔습니다.
- held-out 결과를 본 뒤에는 방법을 고치거나 다시 채점하지 않았습니다. Main 1발화 차이를 메우는 조합을 held-out 점수를 보고 고르면 held-out에 맞춘 조정이 되기 때문입니다.

### Starter (개발용, Main 70발화 · Hard 52발화) — 설정을 여기서 정했으므로 참고용

| 방법 | Main 불변 정답률 | Hard 불변 정답률 |
|---|---:|---:|
| Hellcat timing | 100% (70/70) | 98.1% (51/52) |
| Hellcat acoustic | 100% (70/70) | 84.6% (44/52) |
| MOSS + 재연결·확인 (주최 측 표) | 100% (eval 37/37) | 80.8% (42/52) |
| WeSpeaker ResNet34-LM (주최 측 표) | 100% (eval 37/37) | 78.8% (41/52) |

## 2. 방법

입력은 주최 측 `make_condition_inputs.py`가 만든 조건별 WAV와 `condition_inputs.jsonl`(등록 음성 구간, 발화 시작·끝 시각)뿐입니다. 정답, 전사, AMI 주석, 화자별 마이크 음성은 쓰지 않습니다.

공통 단계 (두 제출 모두):

1. 조건 WAV에서 등록 음성과 각 발화를 잘라 냅니다. 2초보다 짧은 조각은 2초가 될 때까지 반복해 붙입니다.
2. 화자 임베딩 모델 6개로 임베딩을 뽑고, 화자별 등록 음성 2개의 평균(기준 벡터)과 코사인 유사도를 구해 6개 모델의 평균을 점수로 씁니다.
3. 기준 벡터 보강 1회: 길이 1초 이상이고, 그 발화 자신의 점수 1위가 현재 판정과 같고, 1·2위 점수 차가 0.1 이상인 발화를 그 화자의 기준 벡터에 더한 뒤(가중치 = min(길이, 3초)/3초, 반복하지 않은 원래 조각의 임베딩 사용) 다시 점수를 냅니다.

제출별 차이:

- **acoustic (보조)**: 발화마다 점수가 가장 높은 화자를 고릅니다. 다른 발화의 시각은 쓰지 않습니다.
- **timing (주 제출)**: 주어진 발화 시각에서 읽을 수 있는 두 가지를 점수에 더해 클립 전체를 한꺼번에 풉니다(정확한 동적 계획법).
  - 시간이 0.05초 넘게 겹치는 두 발화는 서로 다른 화자여야 한다 → 같은 화자로 두면 벌점 1.0.
  - 한 발화의 끝 시각과 다른 발화의 시작 시각이 같으면 같은 사람이 이어 말한 것일 가능성이 높다 → 같은 화자로 두면 가점 0.2.
  - Starter 정답으로 확인한 근거: 겹치는 발화 쌍 35개(0.05초 넘게 겹치는 쌍 32개 포함)가 모두 다른 화자였고, 끝·시작 시각이 같은 쌍 60개 중 59개가 같은 화자였습니다.

10개 조건이 같은 답을 내는 이유: 조건마다 그 조건의 WAV를 실제로 처리하지만, 무음 길이가 0.5초 단위(8,000샘플)라 잘라 낸 조각이 샘플 단위로 같습니다. 화자는 ID 순, 등록 음성은 내용 해시 순으로 처리하고 시각은 차이만 쓰므로 등록 순서와 앞 무음이 결과에 들어갈 길이 없습니다. 임베딩은 잘라 낸 음성 바이트의 해시로 저장해 두는데, held-out에서 첫 조건 이후 9개 조건은 새로 계산한 임베딩이 0개였습니다(`run_manifest.json`의 `new_embeddings_computed_per_condition`).

## 3. 모델과 출처·라이선스

모두 WeSpeaker 프로젝트가 Hugging Face에 공개한 ONNX 파일이며(VoxCeleb2 dev 학습), revision을 고정해 내려받았습니다. 라이선스는 각 모델 카드 표기 기준입니다. SHA256은 `results/run_manifest_timing.json`의 모델 항목에 있습니다.

| 이름 | 저장소 | revision | 라이선스 |
|---|---|---|---|
| resnet34 | Wespeaker/wespeaker-voxceleb-resnet34-LM | f0c48c29 | CC BY 4.0 |
| resnet152 | Wespeaker/wespeaker-voxceleb-resnet152-LM | 4adba152 | Apache-2.0 |
| resnet221 | Wespeaker/wespeaker-voxceleb-resnet221-LM | 26732f43 | Apache-2.0 |
| resnet293 | Wespeaker/wespeaker-voxceleb-resnet293-LM | 6e6bffe5 | CC BY 4.0 |
| ecapa1024 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn1024-LM | 4a2565b2 | Apache-2.0 |
| dfresnet114 | Wespeaker/wespeaker-voxceleb-gemini-DFresnet114-LM | 7363a2fc | Apache-2.0 |

- 특징 추출은 주최 측 WeSpeaker baseline과 같은 설정입니다(80차 Kaldi fbank, 25/10ms, 발화 단위 평균 제거).
- 실행 패키지: numpy 2.2.6, onnxruntime 1.23.2, kaldi-native-fbank 1.23.3, Python 3.10.11. CPU만 사용했습니다(스레드 8개).
- 데이터: AMI Meeting Corpus (AMI Consortium, CC BY 4.0). 음성은 주최 측 저장소에 들어 있는 파일만 썼고 AMI 원본을 따로 내려받지 않았습니다. 음성을 다시 배포하지 않으며 예측 파일만 냅니다.

## 4. Starter에서 정한 것

held-out 정답은 주최 측 채점기 외에는 열지 않았습니다. 개발용 스크립트(`dev_*.py`)는 경로에 `heldout`이 있으면 정답 파일을 열지 않고 멈춥니다.

| 항목 | 정한 값 | 근거 (Starter) |
|---|---|---|
| 모델 | 6개, 같은 가중치 | CAM++는 이 특징 추출 설정에서 Main 21/70으로 우연 수준이라 뺐습니다. 나머지는 골라내지 않고 모두 썼습니다(작은 자료에서 조합을 고르면 과하게 맞춰지기 때문). |
| 겹침 벌점 | 1.0 | 0.3–10에서 Hard 51–52/52로 거의 같음. 0.1–0.2는 낮음. |
| 이어 말함 가점 | 0.2 | 0.1–0.5에서 Hard 51–52/52로 거의 같음. |
| 기준 벡터 보강 | 1회, 점수 차 0.1, 1초 이상 | acoustic에서 Hard 42–43 → 44/52. 값들을 바꿔도 거의 같음. timing에서는 50 → 51/52. |
| 짧은 조각 반복 | 2초까지 | 최종 구성 기준으로 Starter에서는 같고(51/52, 44/52), 아래의 더 어려운 점검에서 1발화 늘었습니다(48→49, 43→44). 차이가 작아 근거는 약합니다. |

Starter가 쉬워서(Hard 51/52) 값 사이 차이가 잘 보이지 않았습니다. 그래서 Starter만으로 더 어려운 점검을 하나 만들었습니다. 각 클립에 다른 Starter 회의의 등록 화자를 "말하지 않는 후보"로 추가해 후보를 11–12명으로 늘린 것입니다. 이 점검에서도 timing은 Main 69/70, Hard 49/52였고(acoustic 69/70, 44/52), 위 값들은 결과가 거의 변하지 않는 구간 안에 있었습니다.

해 보고 뺀 것:

- CAM++ 모델 (위와 같음).
- 발화 앞뒤로 0.15초 더 잘라 넣기: 이득 없음.
- 다른 발화와 겹치지 않는 부분만 잘라 쓰기: 이득 없음.
- 끝·시작이 같은 발화를 하나로 완전히 묶기: 잘못 이어진 쌍 하나 때문에 Main이 63–64/70으로 떨어져, 가점 방식으로 바꿈.
- "짧은 간격 뒤에는 화자가 바뀐다"는 가점: 효과 없어 뺌.

해 보지 않은 것: 겹친 구간의 음성 분리, 다른 계열 모델(TitaNet, WavLM 등). Starter로 검증할 방법과 시간이 부족했습니다.

## 5. Held-out 채점 횟수

- 설정 고정: 2026-12-10 00:46. 고정한 코드 파일의 SHA256을 `results/FREEZE.txt`에 남겼고, 채점 직전에 같은 값인지 확인했습니다.
- **우리 방법의 held-out 채점: 2회** (02:14, timing 1회 · acoustic 1회). 두 방법과 주·보조 구분은 채점 전에 정했습니다. 기록: `results/HELDOUT_SCORING_LOG.txt`.
- 그 밖에, 주최 측 비교 모델 3개의 제출 파일(`runs/speaker_heldout_01/submissions/`)을 같은 채점기로 돌려 표의 숫자가 그대로 나오는지 확인했습니다(우리 방법 채점이 아님). 출력: `results/organizer_baselines_heldout.txt`.
- held-out 정답을 발화 단위로 들여다보는 오류 분석은 하지 않았습니다.

## 6. 한계

- Main은 주 제출이 표 1위보다 1발화 낮습니다. 70발화에서 1발화는 1.4%p입니다.
- timing의 이득은 **발화 구간이 정답 주석에서 주어진다**는 조건에 기대고 있습니다. 구간을 스스로 찾아야 하는 환경에서는 "겹치면 다른 화자", "끝과 시작이 같으면 같은 화자"를 이만큼 정확히 알 수 없습니다. 주최 측이 이 정보를 쓰는 것을 과제 취지 밖으로 볼 수 있습니다.
- 주최 측은 평가를 개편 중입니다(비공개 음성, Hard 중심 순위, 통합 모델 개선 중심). 이 방법은 화자 임베딩만 쓰는 방식이라 개편 뒤에는 참고 비교군으로 분류될 수 있습니다.
- held-out 정답이 저장소에 공개돼 있습니다. 위 절차를 지켰다는 것은 기록(고정 시각, 해시, 채점 기록)으로만 보일 수 있습니다.
- 표본이 작습니다(회의 8개, Main 70 · Hard 175). Starter에는 held-out의 "겹침 밀집" 구간 유형이 없습니다.
- 겹친 두 발화가 거의 같은 시간대를 차지하면 누가 어느 쪽인지 음성만으로 가르기 어렵습니다. 음성 분리는 쓰지 않았습니다.

## 7. 다시 실행하기

```bash
export T_SPK_DATA=/path/to/big/folder          # 모델·임베딩·출력이 놓일 곳
export CUDA_VISIBLE_DEVICES=
git clone https://github.com/coldbay/speaker-invariance-challenge $T_SPK_DATA/repo
uv venv --python 3.10 $T_SPK_DATA/venv && uv pip install --python $T_SPK_DATA/venv/Scripts/python.exe -r requirements.txt
PY=$T_SPK_DATA/venv/Scripts/python.exe

$PY download_models.py                                                    # 모델 7개 (약 410MB), SHA256 기록
(cd $T_SPK_DATA/repo && $PY speaker_project/make_condition_inputs.py --data data/ami/heldout --output ../cond_heldout)
$PY run_conditions.py $T_SPK_DATA/cond_heldout $T_SPK_DATA/out/heldout_timing --system timing
$PY run_conditions.py $T_SPK_DATA/cond_heldout $T_SPK_DATA/out/heldout_acoustic --system acoustic
$PY check_predictions.py $T_SPK_DATA/out/heldout_timing $T_SPK_DATA/repo/data/ami/heldout   # 정답 없이 형식·조건 간 일치 확인
(cd $T_SPK_DATA/repo && $PY speaker_project/evaluate_submission.py --predictions ../out/heldout_timing)
```

Starter는 `--data data/ami/prepared`로 같은 순서를 따르면 됩니다. held-out 8개 클립 × 10조건 실행은 CPU 8스레드에서 약 3분 걸렸습니다.

## 8. 파일

코드 (``):

| 파일 | 내용 |
|---|---|
| `config.py` | 고정한 설정 |
| `pipeline.py` | 자르기, 점수 계산, 기준 벡터 보강, 클립 단위 풀이 |
| `embedder.py` | 특징 추출, ONNX 임베딩, 음성 바이트 해시로 저장 |
| `run_conditions.py` | 10개 조건 실행 → `<조건>.jsonl` 10개 |
| `check_predictions.py` | 정답 없이 예측 파일 점검 |
| `download_models.py`, `common.py`, `requirements.txt` | 모델 내려받기, 공통 경로 |
| `dev_scores.py`, `dev_eval.py`, `dev_eval2.py`, `dev_check.py`, `dev_check2.py`, `dev_variants.py` | Starter 전용 개발 실험 |
| `SUBMISSION_DRAFT.md` | 제출용 글 초안 |

결과 (``):

| 경로 | 내용 |
|---|---|
| `submission\predictions_timing\` | 주 제출 예측 파일 10개 |
| `submission\predictions_acoustic\` | 보조 제출 예측 파일 10개 |
| `out\heldout_timing_score.txt`, `heldout_acoustic_score.txt` (+`.json`) | 채점기 출력 |
| `out\starter_timing_score.txt`, `starter_acoustic_score.txt` (+`.json`) | Starter 채점기 출력 |
| `results/organizer_baselines_heldout.txt` | 주최 측 비교 모델 3개 재확인 |
| `out\heldout_timing\run_manifest.json` | 설정, 모델 해시, 조건별 새 임베딩 수 |
| `results/FREEZE.txt`, `HELDOUT_SCORING_LOG.txt` | 고정 시각·해시, 채점 기록 |
| `dev_*.log` | Starter 실험 기록 |
