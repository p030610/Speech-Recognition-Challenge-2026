# 17조 KDF v2 (기말, Track 1) — Hellcat 참가 기록

- 과제: 한국어 음성이 사람 목소리인지, 생성기 5종(kNN-VC, MMS-TTS, OpenVoice v2, Qwen3-TTS, XTTS-v2)이 만든 것인지 가려내기
- 평가 방식: 생성기를 하나씩 빼고 학습한 탐지기가, 뺀 생성기의 가짜를 얼마나 놓치는지 잽니다. 임계값은 "진짜 음성 vs 학습에 넣은 생성기"의 EER 지점으로 정합니다(주최 측 규칙 R1). 순위는 **가장 못 잡는 생성기의 미탐지율**입니다.
- 채점: 주최 측 `v2/scripts/run_logo.py`, 학습 화자 80 % 추출 seed 3개(2026, 2027, 2028) 평균

## 결과 (eval, %, seed 3개 평균)

| 시스템 | 최악 미탐지 ↓ | 평균 미탐지 ↓ | 최악 EER | Zeroth 오경보 | FLEURS 오경보 |
|---|---|---|---|---|---|
| 주최 측 B1 고정 특징 | 99.7 | 20.3 | — | 0.3 | 78.8 |
| 주최 측 B2 미세조정 | 85.4 | 17.4 | — | 0.0 | 97.6 |
| **Hellcat** | **2.0** | **0.4** | 2.9 | 2.6 | 99.5 |

뺀 생성기별 미탐지: kNN-VC 0.0, MMS-TTS 0.0, OpenVoice v2 0.0, Qwen3-TTS 2.0(seed 범위 1.5~2.9), XTTS-v2 0.0.

**약점:** FLEURS의 진짜 음성은 거의 전부 가짜로 판정합니다(99.5 %). 학습한 진짜 음성(Zeroth)과 녹음 환경이 달라서 생기는 문제이고, 주최 측 시스템에서도 같은 현상이 보입니다(78.8 %, 97.6 %). 순위 지표에는 들어가지 않습니다.

## 방법 (`code/final_v3.py`)

모델은 학습하지 않습니다. 고정된 자기지도 모델에서 특징을 뽑아 선형 분류기만 학습합니다.

1. **특징 세 가지 (모두 고정).** 0.1초씩 양 끝을 잘라낸 뒤, 층마다 시간축 평균과 표준편차를 이어 붙입니다.
   - XLS-R 300M 1~8층
   - XLS-R 300M 5~8층
   - WavLM-large 2~5층
2. **특징마다 분류기 하나.** 표준화 + L2 로지스틱 회귀(C=1). 진짜 = 그 seed가 뽑은 train 화자의 사람 음성(c0), 가짜 = 같은 화자에 대한 "학습에 넣은 생성기"의 c0 음성.
3. **점수 맞추기.** 세 분류기 점수를 각각 기준 집단(dev 진짜 음성 + 그 seed에서 뽑히지 않은 train 화자 11명의 진짜 음성)의 평균·표준편차로 표준화해 평균냅니다.
4. **점수 상한.** 기준 집단 점수의 99.5 % 분위수에서 자릅니다. 그 위는 모두 "똑같이 가짜"로 봅니다. 처음 보는 생성기의 점수가 학습한 생성기보다 낮게 나와도, 진짜보다 높기만 하면 임계값을 넘도록 하는 장치입니다.

모델을 미세조정하는 방법(`code/train_v2.py`, 외부 진짜 음성과 공개 코덱 가짜 추가)도 실험했지만 제출에는 쓰지 않았습니다.

## 설정을 고른 방법과 eval 채점 이력

- 설정은 train과 dev로만 골랐습니다. 주최 측 R1 규칙을 dev 화자 절반씩으로 재현한 `code/logo.py`와, 화자가 바뀌는 상황을 흉내 낸 `code/exp3.py`(31명)를 썼습니다.
- 설정은 eval 채점 전에 `results/frozen_config.txt`에 적어 고정했습니다.
- **eval은 두 번 채점했습니다.**

  | 순서 | 설정 | 최악 미탐지 | Zeroth 오경보 |
  |---|---|---|---|
  | 1 | XLS-R 1~8층 하나, dev 진짜 98 % 분위수 상한 (`code/final_v2.py`) | 4.2 | 6.0 |
  | 2 | 위의 세 특징 평균, 더 넓은 기준 집단, 99.5 % 상한 (`code/final_v3.py`) | **2.0** | **2.6** |

  1차 뒤 오경보를 줄이려고 train·dev만으로 설정을 고쳤습니다. 다만 "다시 고친다"는 결정은 1차 eval 점수를 본 뒤에 내렸습니다.

## 규칙 관련

- 각 조건에서 뺀 생성기의 음성은 학습에 쓰지 않았습니다.
- 외부 데이터는 쓰지 않았습니다. 사전학습 모델은 `facebook/wav2vec2-xls-r-300m`, `microsoft/wavlm-large` 두 개이고 둘 다 고정입니다.
- FLEURS는 채점 스크립트가 요구해서 점수만 냈고, 다른 용도로는 쓰지 않았습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `code/final_v3.py` | **제출 설정** (특징 세 개, 분류기 평균, 상한) |
| `code/final_v2.py` | 1차 eval 채점 설정 |
| `code/feats.py`, `det.py` | 고정 모델 특징 추출, 공통 모델·채점 함수 |
| `code/logo.py`, `exp_logo.py`, `exp2.py`, `exp3.py`, `diag_dev.py`, `probe.py` | 주최 측 규칙의 dev 재현, 설정 실험, 진단 |
| `code/train_v2.py`, `xdata.py` | 미세조정 실험 (제출하지 않음) |
| `code/mk_eval_gen.py`, `mk_train_now.py`, `regen_short.py`, `gen_all.bat`, `gen_qwen_train.bat`, `setup_envs.sh` | 주최 측 스크립트로 train·dev 음성 다시 만들기, 환경 설정 |
| `results/frozen_config.txt` | 채점 전에 고정한 설정 기록 (1차, 2차) |
| `results/logo_hellcat2_eval.txt`, `.json` | 제출 설정의 eval 채점 결과 |
| `results/logo_hellcat_eval.txt` | 1차 설정의 eval 채점 결과 |
| `results/hellcat_kdf_v2_scores.zip` | 제출한 점수 파일 18개 (조건 6개 × seed 3개) |

## 재현

```bash
# 주최 측 v2 스크립트로 train·dev·eval 음성과 protocol을 만든 뒤
python code/feats.py facebook/wav2vec2-xls-r-300m <list.csv> <out.npz>   # 특징 추출 (WavLM-large도 같은 방법)
python code/final_v3.py --q 0.995 --out results/hellcat2
python v2/scripts/run_logo.py --data_dir kdf_data --split eval --scores_dir results/hellcat2 --tag hellcat2
```
