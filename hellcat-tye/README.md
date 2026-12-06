# Hellcat — Trust Your Ears (tye-ko-asr-v2) 제출 코드

3조 챌린지 [Trust Your Ears](https://github.com/jhparktime/TURST-YOUR-EARS)의 Public Eval 409개에 대한 Hellcat 팀 제출물과 재현 코드입니다.

| 항목 | 값 |
|---|---|
| 팀명 | Hellcat |
| 데이터 / 채점 | `tye-ko-asr-v2` / `ko-correction-v2` |
| 사용 입력 | 음성 + ASR 초안 (both) |
| Public Eval Micro CER | **0.8923 %** (주최 측 채점 코드로 로컬 채점한 값, 5차) |
| 제출 파일 | `results/hellcat_eval_submission.csv` |

## 방법 요약

1. **후보 전사 9개** — 미세조정한 음성인식 모델들과 초안을 후보로 씁니다.
2. **숫자 표기 정리** — 후보에 아라비아 숫자·로마자가 있으면, 정렬해서 그 구간만 미세조정 Whisper의 출력(한글 표기)으로 바꿉니다. 소수점 "점"은 "쩜"으로 바꿉니다. 두 규칙 모두 Train 정답의 표기 관찰에서 나왔습니다.
3. **ROVER 결합** — 문자 단위 가중 투표. 가중치는 Train 교차 예측에서만 탐색했습니다.
4. **수정안 재채점** — 결합 결과와 다른 소수 의견(3글자 이하 구간)을 하나씩 심사합니다. 근거는 (a) 미세조정 Whisper 두 개가 음성에 대해 매긴 teacher-forcing 로그확률, (b) 한국어 LLM 두 개의 문장 로그확률, (c) 득표 비율과 제안한 시스템입니다. 채택 여부는 Train에서만 학습한 gradient boosting 분류기가 정합니다.
5. **SenseVoiceSmall 추가 (4·5차, 2026-12-07)** — 추가 학습 없는 SenseVoiceSmall을 다섯 재생 속도(0.9–1.1)로 돌린 전사를 (a) 결합 후보에 넣고(후보 9개 평균 가중치의 0.5배씩), (b) 수정안 심사에 SenseVoice CTC 로그확률(속도 0.9·1.0·1.1 합)과 전사 일치도를 근거로 추가했습니다. 언어 모델은 Kanana 1.5 2.1B, Midm 2.0 Mini로 바꿨습니다.

| 단계 | Train (교차 예측) | Public Eval |
|---|---|---|
| 초안 그대로 | 8.833 | 11.766 |
| 1차: 후보 5개 결합 | 1.811 | 2.228 |
| 2차: 후보 9개 결합 | 1.647 | 1.951 |
| 3차: 수정안 재채점 | 1.237 | 1.325 |
| 4차: 3차 + SenseVoice 일치도 | 1.059 | 1.169 |
| 5차: SenseVoice 결합 + 재채점 | 0.919 | **0.892** |

4·5차의 결합 가중치(0.5/1.0), 분류기 종류와 기준값은 모두 Train 반복 5-fold 교차검증 CER로 골랐습니다. Public Eval은 채점에만 썼습니다. (`results/summary_r4.json`, `results/summary_r5.json`)

## 규칙 준수 사항

- **학습 데이터**: Train 472개의 음성·초안·정답만 사용했습니다. 외부 음성·텍스트 데이터는 추가하지 않았습니다.
- **Eval 정답**: 채점에만 사용했습니다. 모델 가중치, 숫자 표기 규칙, 결합 가중치, 재채점 분류기와 그 설정(모델 종류·기준값)은 모두 Train에서만 정했습니다.
- **Train에서의 선택 방법**: Train을 5등분해, 각 구간을 뺀 나머지로 학습한 모델이 그 구간을 예측합니다(out-of-fold). 결합 가중치와 재채점 분류기는 이 예측으로만 맞췄습니다. 재채점용 음성 점수도 Train 발화에는 그 발화를 보지 않은 구간 모델을 썼습니다.
- **Eval/Test 발화 추가 학습 없음**: Zeroth Korean 원본이나 그것으로 미세조정된 공개 모델은 쓰지 않았습니다. Eval 예측을 다시 학습에 쓰는 일(pseudo-labeling)도 하지 않았습니다.
- **수작업 없음**: 모든 Eval 발화에 같은 자동 절차를 적용했습니다. 문장별 예외나 정답 조회는 없습니다.
- **사전학습 노출**: 아래 공개 모델들의 사전학습 데이터에 Zeroth Korean이 포함됐는지는 **불명확**합니다.

## 사용한 공개 사전학습 모델

| 모델 | Hugging Face revision | 라이선스 | 용도 |
|---|---|---|---|
| openai/whisper-large-v3 | `06f233fe06e710322aca913c1bc4249a0d71fce1` | Apache-2.0 | LoRA 미세조정 2종(rank 32, rank 64), 음성 재채점 |
| openai/whisper-large-v3-turbo | `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` | MIT | LoRA 미세조정, 음성 재채점 |
| openai/whisper-large-v2 | `ae4642769ce2ad8fc292556ccea8e901f1530655` | Apache-2.0 | LoRA 미세조정 |
| Qwen/Qwen3-ASR-1.7B | `7278e1e70fe206f11671096ffdd38061171dd6e5` | Apache-2.0 | zero-shot 전사, 전체 미세조정 2종 |
| kakaocorp/kanana-1.5-8b-instruct-2505 | `c963a5f4f6496c749f94064a20b33028b0db9f19` | Apache-2.0 | 문장 로그확률 (추가 학습 없음) |
| K-intelligence/Midm-2.0-Base-Instruct | `35479c5fc9a18a5db7cc6dbadcf1db68db7beab0` | MIT | 문장 로그확률 (추가 학습 없음) |
| FunAudioLLM/SenseVoiceSmall | `3847d57b6bdf2dd8875cb1508d2af43d80a16bf7` | 모델 카드의 라이선스 | 4·5차: 전사, CTC 로그확률 (추가 학습 없음) |
| kakaocorp/kanana-1.5-2.1b-instruct-2505 | `7df4bc35ccd610e451809d7106e1c3cf82bfd44c` | Apache-2.0 | 5차: 문장 로그확률 (추가 학습 없음) |
| K-intelligence/Midm-2.0-Mini-Instruct | `383eb221c52a32278f1985257b264ade8d982e60` | MIT | 5차: 문장 로그확률 (추가 학습 없음) |

revision은 2026-11-29 기준 Hugging Face의 최신 커밋이며, 실행 시 revision을 고정하지 않고 받았습니다. Qwen 미세조정은 [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)의 `finetuning/qwen3_asr_sft.py`(2026-11-28 시점 main)를 그대로 사용했습니다.

## 후보와 학습 설정

모든 Whisper LoRA: 대상 모듈 `q_proj, k_proj, v_proj, out_proj, fc1, fc2`, alpha = 2 × rank, dropout 0.05, AdamW(weight decay 0.01), OneCycle 학습률, bf16 autocast, SpecAugment(주파수·시간 마스크 각 2개), 속도 변형 0.9–1.1(확률 0.5), 추론은 beam 5에 숫자·로마자·기호 토큰 억제.

| 후보 | 기반 모델 | 설정 | 시드 (구간 0–4 / 전체) |
|---|---|---|---|
| `w_ft` | whisper-large-v3 | rank 32, 6 에폭, lr 1e-4, 배치 4 | 0–4 / 99 |
| `w_ft_b` | whisper-large-v3 | rank 64, 8 에폭, lr 1e-4, 배치 4 | 100–104 / 199 |
| `w_turbo_ft` | whisper-large-v3-turbo | rank 32, 8 에폭, lr 1e-4, 배치 8 | 200–204 / 299 |
| `w_v2_ft` | whisper-large-v2 | rank 32, 6 에폭, lr 1e-4, 배치 4 | 300–304 / 399 |
| `q` | Qwen3-ASR-1.7B | zero-shot, language=Korean | — |
| `q_ft` | Qwen3-ASR-1.7B | 전체 미세조정, 3 에폭, lr 1e-5, 배치 8 | 스크립트 기본값 |
| `q_ft_lo` | Qwen3-ASR-1.7B | 전체 미세조정, 3 에폭, lr 2e-6, 배치 8 | 스크립트 기본값 |
| `draft` | 제공된 ASR 초안 | — | — |
| `w_nd` | whisper-large-v3 | zero-shot (최종 결합 가중치 0) | — |

- 구간 나누기: `hc.folds(ids, k=5, seed=0)`.
- 결합(2차): ROVER, `w_nd`를 뺀 8개 후보에 가중치 1.0. 숫자 표기 기준 후보는 `w_ft_b`. (`results/summary_r2.json`)
- 재채점(3차): 득표 8% 이상·3글자 이하 수정안, `GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)`, 채택 기준 0.4. 모델 종류와 기준값은 Train 반복 5-fold 교차검증 CER로 골랐습니다. (`results/summary_r3.json`)
- LLM 점수의 프롬프트: `"다음은 한국어 뉴스 기사의 한 문장이다.\n"` 뒤에 문장을 붙이고 문장 부분의 로그확률만 합산합니다.

## 실행 환경

- 학습·GPU 점수 계산: RTX 5090 32 GB 1장, Python 3.12, torch 2.14.1+cu130, transformers 4.57.6, peft 0.22.0, qwen-asr 0.0.6, datasets 3.6.0.
- 재채점 분류기 학습(`fit_rescore.py`): CPU, Python 3.10, scikit-learn 1.7.2, numpy 1.23.4.
- 소요: 1차 약 66분, 2차 약 133분, 점수 계산 약 6분.

## 재현 절차

```bash
export HC_ROOT=/workspace/hc            # 작업 폴더 (데이터·출력이 이 아래에 생깁니다)
mkdir -p $HC_ROOT/code && cp code/* $HC_ROOT/code/ && cd $HC_ROOT
bash code/setup.sh                      # 패키지 설치, 주최 측 저장소와 참가자 데이터 내려받기(SHA-256 검증)
python -u code/run_all.py               # 1차: w_nd, q, w_ft, q_ft → out/hellcat_eval_final.csv (2.228)
python -u code/run_round2.py            # 2차: w_turbo_ft, w_ft_b, w_v2_ft, q_ft_lo → out/hellcat_eval_r2.csv (1.951)
python -u code/rescore_feats.py         # 3차 점수: out/rescore_feats.json
python -u code/fit_rescore.py           # 3차 판단: out/hellcat_eval_r3.csv (1.325)
python -u code/sensevoice_run.py        # 4·5차: SenseVoiceSmall 다섯 속도 전사 → out/sensevoice.json
python -u code/fit_rescore4.py          # 4차 판단 (1.169)
SV_WEIGHTS="0.5 1.0" python -u code/rescore_feats_r5.py   # 5차 결합·점수 (Whisper fold 어댑터 필요)
python -u code/sv_ctc_score.py rescore_feats_sv0.5.json rescore_feats_sv1.0.json
FEATS_FILE=rescore_feats_sv0.5.json TAG=r5 python -u code/fit_rescore5.py   # 5차 판단 → out/hellcat_eval_r5.csv (0.892)
```

4·5차 점수 계산은 RTX 4070 12 GB, Python 3.11, torch 2.8.0+cu128, transformers 4.57.6, peft 0.17.1, funasr 1.4.29에서 했고, 5차 분류기는 scikit-learn 1.9.1로 학습했습니다. 4·5차 스크립트도 `HC_ROOT` 아래의 `data`, `out`, `adapters`를 기본 경로로 씁니다.

`HC_SMOKE=1 python -u code/run_all.py`는 문장 40개로 전 단계를 빠르게 점검합니다. GPU 학습은 비결정적 연산이 있어 재실행 시 점수가 소수 둘째 자리에서 달라질 수 있습니다.

## 폴더 구성

- `code/` — `hc.py`(데이터·채점·규칙·결합·학습 함수), `rs.py`(수정안 생성·적용), 실행 스크립트.
- `results/hellcat_eval_submission.csv` — 제출한 Eval 예측 (409행, 5차). 3차 예측은 `results/hellcat_eval_r3.csv`.
- `results/sensevoice_transcripts.json` — SenseVoiceSmall의 Train·Eval 다섯 속도 전사.
- `results/candidates/` — 후보별 Train 교차 예측과 Eval 예측, 2차 결합 결과.
- `results/summary*.json`, `results/logs/` — 단계별 설정·점수와 실행 로그.

학습된 가중치는 용량 때문에 올리지 않았습니다. 위 절차로 다시 만들 수 있습니다.

## 출처

음성과 기준 전사는 Zeroth Korean(CC BY 4.0)에서 주최 측이 구성한 `tye-ko-asr-v2`입니다. 이 저장소는 주최 측 데이터를 다시 배포하지 않으며, Eval 예측 문장만 포함합니다.
