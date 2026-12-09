# Hellcat — Cascade vs Direct (한국어 음성 의도 인식) 참가 기록

대상 챌린지: https://github.com/gitminseung/cascade-vs-direct-slu (커밋 `714e6fb`, Team 14)
평가셋: 저장소에 들어 있는 `data/eval/eval.jsonl` + `data/eval/audio` (695 발화, 화자 7명)

## 결과

주최 측 `evaluation/evaluate.py`를 고치지 않고 그대로 돌린 값입니다 (2026-12-10 02:58 KST, 한 번).

| 시스템 | Acc ↑ | Macro-F1 ↑ | ECE ↓ | Latency 중앙값 (ms) ↓ | CER ↓ |
|---|---|---|---|---|---|
| **Hellcat: Qwen3-ASR + Whisper-turbo 전사 2개 → 분류기 4개 평균** | **0.8849** | **0.8374** | 0.0269 | 1224.1 (p90 2995.7) ※ | 0.0398 |
| 주최 측 1위: Whisper-large-v3-turbo → KLUE-RoBERTa | 0.8532 | 0.8066 | 0.0244 | 245.0 | 0.0528 |
| 주최 측 2위: Whisper-small → KLUE-RoBERTa | 0.8273 | 0.7814 | 0.0361 | 208.6 | 0.0995 |
| (참고, 순위 밖) Oracle: 정답 문장 → KLUE-RoBERTa | 0.8791 | 0.8234 | 0.0377 | 9.1 | — |

- 맞힌 발화 수: 615 / 695 (주최 측 1위는 593 / 695). Accuracy +3.17%p, Macro-F1 +3.08%p.
- ECE는 주최 측 1위보다 조금 나쁩니다(0.0269 vs 0.0244).
- ※ 지연시간은 다른 작업이 돌고 있는 공유 GPU에서 잰 값이라 크게 나왔습니다. 아래 "지연시간에 대해" 참고.
- 예측 파일: `results/preds_hellcat_cascade.jsonl` (695줄, 주최 측 preds 형식 그대로. sha256 `67dd93c2…aebe9d4`)
- 주최 측 스크립트가 저장한 값: `results/metrics_hellcat_cascade.json`

## 방법 (Cascade 트랙)

1. **음성 인식 2개를 함께 사용** — 한 발화를 `Qwen/Qwen3-ASR-1.7B`(언어 Korean 고정, 프롬프트 없음)와
   `openai/whisper-large-v3-turbo`(주최 측 baseline과 같은 호출: language=ko, greedy, fp16)로 각각 받아 적습니다.
2. **텍스트 의도 분류기 4개** — 주최 측과 같은 `normalize_text`를 거친 전사문을 넣습니다. 모두 MASSIVE ko-KR `train` 텍스트로만 학습했습니다.

   | 이름 | 사전학습 모델 | 학습 방식 |
   |---|---|---|
   | `klueB2_s44` | klue/roberta-base | 전체 미세조정, lr 3e-5, 5 epoch, seed 44 |
   | `klueL_s42` | klue/roberta-large | 위쪽 8개 층과 분류 머리만 학습(임베딩과 아래 16개 층은 고정), lr 2e-5, 5 epoch |
   | `koelB_s42` | monologg/koelectra-base-v3-discriminator | 전체 미세조정, lr 5e-5, 6 epoch |
   | `kbertB_s42` | klue/bert-base | 전체 미세조정, lr 3e-5, 5 epoch |

   공통: batch 32, AdamW(weight decay 0.01), warmup 10% 뒤 선형 감소, fp16, 최대 64 토큰, 정해 둔 epoch의 마지막 모델 사용(중간에 고르지 않음).
3. **평균** — (분류기 4개 × 전사문 2개) = 8개의 60개 의도 확률을 같은 비중으로 평균하고, 가장 큰 값을 예측으로 냅니다.
   `conf`는 평균 확률에 온도 T=0.95를 적용한 뒤의 최댓값입니다(온도는 예측 라벨을 바꾸지 않습니다).

CER 칸에 쓰이는 `hyp`는 Qwen3-ASR 전사문입니다(audio-train에서 CER이 더 낮았던 쪽: Qwen 0.0476, turbo 0.0563).
두 전사문은 `hyp_qwen`, `hyp_turbo`로 예측 파일에 모두 들어 있습니다.

## 쓴 데이터

| 용도 | 데이터 | 크기 |
|---|---|---|
| 분류기 학습 | MASSIVE 1.1 ko-KR `train` 텍스트 | 11,514 발화 |
| 설정 고르기 (학습에는 안 씀) | Speech-MASSIVE ko-KR `validation` 중 audio-train 쪽 — 주최 측 `prepare_data.py`와 같은 분할(화자 기준, seed 42) | 1,338 발화, 화자 14명 |
| 평가 | 주최 측 저장소의 eval | 695 발화, 화자 7명 |

- 최종 분류기 4개는 audio-train 발화를 학습에 쓰지 않았습니다. 다른 언어 MASSIVE 데이터(`prep_data.py`가 en/ja/zh `train`을 내려받기는 하지만 쓰지 않음), 외부 의도 데이터, 평가셋 음성·정답도 학습에 쓰지 않았습니다.
- 사전학습 모델(모두 공개 가중치): Qwen3-ASR-1.7B, Whisper-large-v3-turbo, klue/roberta-base, klue/roberta-large, koelectra-base-v3, klue/bert-base.

## 규칙을 어떻게 지켰는가

- **분할 재현 확인**: `prep_data.py`는 주최 측과 같은 규칙(GroupShuffleSplit, test_size 0.3, random_state 42, speaker_id 기준)으로
  나눈 뒤, 나온 eval ID 목록이 주최 측 `eval.jsonl`의 ID 목록과 순서까지 같은지 `assert`로 확인합니다(다르면 멈춤).
  audio-train 화자와 eval 화자가 겹치지 않는 것도 `assert`로 확인합니다. 실행 기록: `eval 695 utt / 7 spk, audio-train 1338 utt / 14 spk`.
- **평가 발화 제외**: MASSIVE `dev` 중 eval ID인 행은 주최 측 스크립트와 똑같이 뺐습니다. 남은 text-dev 1,338개는
  audio-train 1,338개와 같은 발화입니다(ID가 같음을 `assert`로 확인). MASSIVE `train`에 eval ID가 없다는 것도 확인합니다.
- **학습**: 최종 분류기 4개는 MASSIVE ko-KR `train` 텍스트로만 학습했습니다. eval 발화도, audio-train 발화도 들어가지 않았습니다.
- **고르기**: 어떤 분류기·어떤 전사문을 평균할지와 온도 T는 audio-train 1,338 발화의 정확도로만 정했습니다(`select_config.py`).
  분류기들이 이 발화를 본 적이 없으므로 그대로 채점했습니다. 고르는 규칙은 조합별 결과를 보기 전에 코드에 적어 두었습니다:
  정확도가 가장 높은 조합에서 0.15%p(2 발화) 안에 드는 것 중 가장 많이 평균하는 조합.
- **평가셋 채점 횟수: 1번.** eval 음성은 ASR 엔진마다 한 번씩만 받아 적었고(이 단계는 `id`, `audio`만 읽음),
  정답과 비교한 것은 마지막에 주최 측 `evaluate.py`를 돌린 1번뿐입니다. 그 전에는 eval 정확도·CER을 한 번도 계산하지 않았고,
  결과를 본 뒤 바꾼 설정도 없습니다. (`evaluate.py`가 이 환경에서 도는지는 지어낸 2줄짜리 파일로 미리 확인했습니다. eval과 무관한 파일입니다.)

## audio-train에서 본 숫자 (설정을 고른 근거, eval 아님, 1,338 발화)

| 설정 | 정답 문장 | turbo 전사 | Qwen 전사 | 두 전사 평균 |
|---|---|---|---|---|
| klue/roberta-base seed 44 (`klueB2_s44`) | 0.8894 | 0.8558 | 0.8647 | 0.8692 |
| klue/roberta-large 위 8층 (`klueL_s42`) | 0.8842 | 0.8416 | 0.8543 | 0.8625 |
| koelectra-base-v3 (`koelB_s42`) | 0.8797 | 0.8453 | 0.8558 | 0.8632 |
| klue/bert-base (`kbertB_s42`) | 0.8819 | 0.8475 | 0.8587 | 0.8685 |
| **위 4개 평균 (최종 설정)** | 0.8976 | 0.8655 | 0.8752 | **0.8857** |

- ASR CER(공백·문장부호 제거): turbo 0.0563, Qwen 0.0476.
- 주최 측 baseline과 같은 구성(turbo → klue/roberta-base 하나)은 여기서 seed에 따라 0.844~0.856이었습니다.
  seed 44 기준으로 올라간 과정: 0.8558 → 분류기 4개 평균 0.8655 → 전사를 Qwen으로 0.8752 → 두 전사 평균 0.8857 (단계마다 약 +1%p).
- 최종 설정의 화자별 정확도는 0.823~0.946으로 화자에 따라 차이가 큽니다.

### 해 보고 뺀 것

- **ASR 전사문으로 분류기 학습**: audio-train의 정답 문장과 ASR 전사문을 학습에 더한 klue/roberta-base(`klueB`)를
  화자가 겹치지 않는 5-fold로 확인했는데, 텍스트만 학습한 것과 차이가 없었습니다(두 전사 평균 0.8722 vs 0.8677~0.8722). 최종 조합에 뽑히지 않았습니다.
- **klue/roberta-base seed 43**: 학습은 했지만 고르는 규칙에서 뽑히지 않았습니다. 텍스트만 학습한 5개 전부 평균은 0.8812, 6개 전부 평균은 0.8797.
- **klue/roberta-large 전체 미세조정**: 공유 GPU 메모리가 모자라 첫 epoch 도중에 중단했습니다. **xlm-roberta-large(+다른 언어 `train`)**: 같은 이유로 시작하지 않았습니다. 둘 다 숫자가 없습니다.

## 재현

```bash
# 빈 작업 폴더에서. PY = torch, transformers, qwen-asr, soundfile, soxr, pyarrow, scikit-learn, jiwer 가 깔린 파이썬
PY=python bash <이 폴더>/run_all.sh
```

| 파일 | 하는 일 |
|---|---|
| `prep_data.py` | 주최 측과 같은 분할 만들기 + 위의 확인들 |
| `asr.py` | audio-train 음성을 ASR로 받아 적기 (고르기용) |
| `train_clf.py` | 텍스트 분류기 학습, audio-train 확률 저장 |
| `select_config.py` | audio-train으로 조합·온도 고르기 → `out/config.json` |
| `infer_e2e.py` | eval 추론 (발화 1개씩, 단계별 시간 측정) → `results/preds_*.jsonl` |
| `slu_common.py` | 공통 함수 (주최 측과 같은 `normalize_text`, ASR 호출) |
| `run_all.sh` | 위 순서대로 전부 실행 |
| `results/`, `out/config.json`, `logs/` | 예측 파일, 고른 설정, 실행 기록 |

학습에 난수와 fp16이 들어가므로 다시 돌리면 숫자가 조금 달라질 수 있습니다. 실제로 쓴 분류기 가중치 4개는 따로 보관하고 있습니다.

## 지연시간에 대해

- 발화 하나씩(batch 1), GPU(RTX 5090)에서 쟀습니다. 발화당 값 = FLAC 읽기 + Qwen 전사 + turbo 전사 + 분류기 4개 시간의 합입니다.
  단계별 중앙값: Qwen 861 ms, turbo 107 ms, 분류기 4개 123 ms.
- GPU를 다른 작업과 같이 쓰고 있어서 한 프로세스가 쓸 수 있는 메모리가 작았습니다. 그래서 ASR 엔진 2개와 분류기를
  **프로세스 3개로 차례로** 돌리고 발화별 시간을 더했습니다(단계가 원래 순서대로 이어지므로, 합이 한 프로세스에서 걸리는 시간과 같은 뜻입니다).
  세부 값은 예측 파일의 `latency_parts_ms`에 있습니다.
- 잴 때 같은 GPU에서 다른 작업이 계속 돌고 있었으므로(사용률 50~100%) 값이 실제보다 크게 나왔고,
  주최 측 표(다른 GPU)와 바로 비교할 수 없습니다. 다만 ASR을 두 번 돌리고 그중 하나가 LLM 기반이라 주최 측 baseline보다 느린 것은 분명합니다.

## 한계

- **느립니다.** 정확도를 위해 ASR 2개와 분류기 4개를 씁니다. 지연시간이 중요한 쓰임에는 맞지 않습니다.
- **평가셋이 작습니다.** 695 발화(화자 7명)라서 정확도의 표준오차가 약 1.2%p입니다. 주최 측 1위와의 차이(22 발화)는 이보다 크지만, 발화별 비교(짝지은 검정)는 하지 못했습니다.
- **조합을 audio-train 1,338 발화에서 골랐습니다.** 후보가 많고(분류기 6개의 부분집합 × 전사 3가지), audio-train 숫자를 여러 번 보면서 분류기를 더 학습해 후보에 넣었기 때문에 audio-train 값 0.8857은 조금 좋게 나온 값일 수 있습니다. seed 44가 뽑히고 seed 43이 빠진 것은 우연 수준의 차이입니다. 평가셋 값은 조합을 정한 뒤 한 번 잰 것입니다.
- **klue/roberta-large는 위 8개 층만 학습했습니다**(공유 GPU 메모리 제한). 그래서 base 모델 하나보다 낮게 나왔습니다. 전체 미세조정이면 더 나을 수 있습니다.
- **ECE는 좋아지지 않았습니다**(0.0269, 주최 측 1위 0.0244).
- Direct 트랙(전사 없이 분류)은 시도하지 않았습니다.
