# Myanmar Speech Recognition & Translation — Hellcat 참가 기록

- 챌린지: [AyeChannPhyo/Speech-Recognition-Challenge](https://github.com/AyeChannPhyo/Speech-Recognition-Challenge)
- 과제: 미얀마어 음성을 받아쓰고(ASR), 그 결과를 영어와 한국어로 번역하기(음성 번역)
- 지표: 미얀마어 CER ↓, 번역 BLEU ↑·chrF++ ↑ (주최 측 `Evaluation_Colab.ipynb`의 `evaluate`, test 777문장, subset all)

## 결과 (test 777문장)

| 시스템 | CER ↓ | 영어 BLEU | 영어 chrF++ | 한국어 BLEU | 한국어 chrF++ |
|---|---|---|---|---|---|
| 주최 측 Gemma 4 그대로 (Cascade) | 0.322 | 1.31 | 18.17 | 0.16 | 4.59 |
| 주최 측 최고: Conformer CTC + Robustness LoRA (Cascade) | 0.127 | 12.57 | 32.52 | 4.07 | 14.40 |
| **Hellcat** | **0.054** | **25.37** | **51.42** | **6.07** | **25.61** |

## 방법

주최 측 시스템은 직접 짠 CTC 인식기나 범용 LLM(Gemma 4)을 썼습니다. Hellcat은 **미얀마어를 이미 아는 다국어 공개 모델**을 골라 주어진 train 데이터로 짧게 미세조정했습니다.

### 1. 인식: SeamlessM4T v2 large + LoRA (`code/ft_seamless.py`)

- Meta의 SeamlessM4T v2는 미얀마어 음성 인식을 기본으로 지원합니다. 그대로 써도 CER 0.111로 주최 측 최고(0.127)보다 낮았습니다.
- LoRA를 음성 인코더(conformer 어텐션·피드포워드)와 텍스트 디코더(자기·교차 어텐션·피드포워드)에 붙였습니다. rank 32, alpha 64, dropout 0.05.
- 학습: 주최 측 train(검증용 300문장 제외), 3 epoch, lr 2e-4, 배치 4 × 누적 4. 디코딩할 때 같은 말이 되풀이되지 않도록 막는 장치를 넣었습니다.
- 결과: CER 0.111 → **0.054**

### 2. 번역: 후보 여러 개 + MBR 선택 (`code/nllb_lora.py`, `code/mbr.py`)

- NLLB-200 distilled 1.3B에 LoRA(rank 32, 전 어텐션·피드포워드)를 붙여, 주최 측 train의 미얀마어 → 영어, 미얀마어 → 한국어 쌍으로 학습했습니다. 한 모델이 두 방향을 모두 맡고, 첫 토큰으로 목표 언어를 정합니다. 3 epoch, lr 2e-4, 배치 8.
- 인식 결과 한 문장마다 번역 후보를 여러 개 만듭니다: NLLB 원본, LoRA epoch 1·2·3, SeamlessM4T v2의 텍스트 번역. NLLB 쪽은 beam 상위 4개씩 받습니다.
- **MBR(최소 베이즈 위험) 선택:** 후보마다 다른 후보 전체와의 chrF++ 평균을 계산해, 가장 "가운데"에 있는 후보를 고릅니다. 정답은 쓰지 않습니다.

| 번역 방법 (같은 인식 결과 위) | 영어 BLEU | 한국어 BLEU |
|---|---|---|
| NLLB 원본 | 21.00 | 4.25 |
| NLLB + LoRA epoch 1 | 25.32 | 6.17 |
| SeamlessM4T v2 텍스트 번역 | 21.75 | 2.43 |
| **MBR (위 후보 전체)** | **25.37** | **6.07** |

## 규칙 관련과 test 채점 이력

- 외부 데이터는 쓰지 않았습니다. 주최 측 train만 썼고, 설정은 train에서 떼어 낸 검증 300문장으로 골랐습니다.
- **test는 두 번 채점했습니다.**

  | 순서 | 인식 | 번역 | CER | 영어 BLEU |
  |---|---|---|---|---|
  | 1 | SeamlessM4T v2 그대로 | NLLB + LoRA epoch 2 | 0.111 | 20.20 |
  | 2 | SeamlessM4T v2 + LoRA epoch 3 | MBR | **0.054** | **25.37** |

  2차 설정은 검증 세트로만 정했지만, "더 개선한다"는 결정은 1차 test 점수를 본 뒤에 내렸습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `code/mm_prep.py` | 주최 측 parquet → 16 kHz wav + 목록, 검증 300문장 떼어 내기 |
| `code/mm_zeroshot.py` | 공개 모델 그대로 쓰기 점검 |
| `code/ft_seamless.py`, `asr_lora_run.py` | SeamlessM4T v2 LoRA 학습, 인식 실행 |
| `code/nllb_lora.py` | NLLB-200 LoRA 학습과 번역 |
| `code/mbr.py` | 번역 후보 만들기와 MBR 선택 |
| `code/mm_metrics.py` | 주최 측 채점 코드 (Colab 노트북에서 옮김) |
| `code/mm_test.py`, `*.bat` | test 실행 명령 (1차 `test_run.bat`, 2차 `test_run2.bat`) |
| `results/hellcat_myanmar_test_predictions.zip` | 제출한 test 예측 (주최 측 jsonl 형식) |
| `results/leaderboard_rows.csv` | 순위표에 넣을 줄 |
| `logs/` | 학습·검증·test 실행 기록 |

## 제출

- PR: [AyeChannPhyo/Speech-Recognition-Challenge#1](https://github.com/AyeChannPhyo/Speech-Recognition-Challenge/pull/1)
