# Hellcat — KDF (Korean Deepfake-voice Detection Challenge) 제출 코드

17조 챌린지 [KDF](https://github.com/JunYoungHur/kdf-challenge)의 Eval 1,371개에 대한 Hellcat 팀 결과와 재현 코드입니다.

| System | EER unseen ↓ (순위 기준) | EER seen ↓ | EER all ↓ | vocos ↓ | bigvgan ↓ |
|---|---|---|---|---|---|
| **Hellcat v3** | **4.60** | **0.00** | **3.45** | **0.00** | **4.60** |
| B1 AASIST zero-shot (주최 측) | 50.11 | 9.41 | 33.48 | 9.41 | 50.11 |
| B0 Shortcut control (주최 측 대조군) | 49.45 | 50.77 | 50.55 | 50.77 | 49.45 |

값은 %, 낮을수록 좋습니다. Hellcat 수치는 주최 측 `evaluation/evaluate.py`로 채점했습니다 (`results/v3/score_hellcat_v3.json`). 제출 점수 파일은 `results/v3/scores_hellcat_v3.csv`입니다.

## 방법

음성 한 개를 받아 "가짜일수록 높은 점수"를 내는 모델 두 개의 점수를 평균합니다.

- **모델**: `microsoft/wavlm-large`와 `facebook/wav2vec2-xls-r-300m`을 각각 전체 미세조정. 모든 층 출력의 가중합 → 시간축 평균·표준편차 → 2층 MLP → 로짓.
- **가짜 학습 데이터**: 진짜 음성을 공개 보코더·코덱 18종으로 다시 합성한 복사본. **BigVGAN은 어떤 형태로도 쓰지 않았습니다.**
- **진짜 학습 데이터**: KDF train 1,500개 + 공개 음성 6,000개 (아래 표). 화자와 녹음 환경을 넓히기 위한 것입니다.
- **학습 방식**
  - 가짜 구간을 볼 때 같은 시간 구간의 진짜 원본을 함께 봅니다 (내용·화자가 같으므로 합성 흔적만 다릅니다).
  - 코덱류는 원본과 파형이 맞물리므로, 절반의 확률로 `진짜 + β·(가짜 − 진짜)`, β∈[0.25, 1]인 약한 가짜를 씁니다.
  - 60% 확률로 녹음 환경을 바꿉니다: 완만한 EQ(±8 dB), 30% 확률의 대역 제한(5.5–8 kHz), 50% 확률의 저수준 잡음(SNR 25–50 dB). 진짜와 그 복사본에 같은 변형을 적용합니다.
  - 4초 구간, 배치 16(8쌍), AdamW, 학습률 2e-5(머리는 1e-3), OneCycle, 6,000스텝, bf16, seed 0.
- **추론**: 파일 전체(앞뒤 0.1초 제외)를 한 번 통과시킵니다. 모델별 로짓을 KDF **dev** 진짜 음성의 평균·표준편차로 표준화한 뒤 평균합니다. 파일 이름, 폴더, 다른 파일의 정보는 쓰지 않습니다.

## 규칙 준수 사항

- **unseen 합성기**: BigVGAN으로 만든 음성, BigVGAN 모델, BigVGAN 가중치를 학습·검증·설정에 쓰지 않았습니다. BigVGAN에서 파생된 모델도 쓰지 않았습니다.
- **Eval**: Eval 파일은 학습에 쓰지 않았습니다. 설정(모델, 스텝 수, 학습 방식, 스펙트럼 분기 사용 여부)은 KDF dev와 별도의 외부 점검 세트로만 정했습니다.
- **Eval 채점 이력** (숨기지 않고 적습니다): 개발 중 Eval을 네 번 채점했습니다.

  | 순서 | 시스템 | EER unseen | 비고 |
  |---|---|---|---|
  | 1 | v1 (합성기 13종, 2,000스텝) | 20.79 | 점수 분포도 한 번 확인 |
  | 2 | v2 (합성기 18종, 6,000스텝, 스펙트럼 분기 합산) | 19.69 | |
  | 3 | v2에서 스펙트럼 분기를 뺀 것 | 18.60 | 2번의 부산물 파일을 채점 |
  | 4 | **v3** (진짜 음성 추가, 녹음 환경 변형) | **4.60** | 제출 |

  각 버전의 구성은 채점 전에 dev에서 고정했습니다. 다만 "더 개선한다"는 결정은 Eval 점수를 보고 내렸습니다. v3의 개선 방향(진짜 음성의 다양성)은 Eval이 아니라 외부 한국어 음성(FLEURS)으로 확인했습니다: v2 모델이 낯선 녹음 환경의 진짜 음성을 가짜 쪽으로 판정했습니다 (`results/v3/x1.log`).
- **외부 자원**: 아래에 전부 적었습니다.
- **정답 정보**: `protocol.csv`의 label·generator 열과 파일 이름은 추론 입력이 아닙니다. 채점 단계에서 주최 측 `evaluate.py`만 읽습니다.

## 사용한 외부 자원

### 사전학습 모델 (탐지기의 출발점)

| 모델 | Hugging Face revision | 라이선스 (모델 카드) |
|---|---|---|
| microsoft/wavlm-large | `c1423ed94bb0` | 표기 없음 |
| facebook/wav2vec2-xls-r-300m | `1a640f32ac3e` | Apache-2.0 |

두 모델 모두 자기지도 학습 모델이며, 위조 음성 탐지 데이터로 학습된 모델은 쓰지 않았습니다.

### 가짜 음성을 만드는 데 쓴 합성기 18종

| 이름 | 모델 | 동작 주파수 | 라이선스 (모델 카드) |
|---|---|---|---|
| vocos | KDF가 제공한 Vocos 가짜 (charactr/vocos-mel-24khz) | 24 kHz | MIT |
| vocos_enc, vocos_enc12 | charactr/vocos-encodec-24khz (6 / 12 kbps) | 24 kHz | MIT |
| hifigan_t5 | microsoft/speecht5_hifigan | 16 kHz | MIT |
| sb_hifigan_16 | speechbrain/tts-hifigan-libritts-16kHz | 16 kHz | Apache-2.0 |
| sb_hifigan_22 | speechbrain/tts-hifigan-libritts-22050Hz | 22.05 kHz | Apache-2.0 |
| sb_hifigan_lj | speechbrain/tts-hifigan-ljspeech | 22.05 kHz | Apache-2.0 |
| encodec_3 / 6 / 12 / 24 | facebook/encodec_24khz (3, 6, 12, 24 kbps) | 24 kHz | 표기 없음 |
| dac_16, dac_24, dac_44 | descript/dac_16khz, dac_24khz, dac_44khz | 16 / 24 / 44.1 kHz | 표기 없음 |
| mimi | kyutai/mimi | 24 kHz | CC BY 4.0 |
| snac | hubertsiuzdak/snac_24khz | 24 kHz | MIT |
| univnet | dg845/univnet-dev | 24 kHz | BSD-3-Clause |
| griffinlim | torchaudio Griffin-Lim (신경망 아님) | 16 kHz | — |

만드는 절차는 주최 측과 같습니다: 16 kHz → 합성기 주파수 → 합성기 → 16 kHz (librosa), `common.align_to`로 시간 정렬, 원본과 같은 길이, `common.rms_normalize`. 주최 측 배포본에는 가공된 음성만 있어서 가공된 진짜 파일에서 출발했고, 그 차이는 양 끝에만 생기므로 학습·추론 모두 파일 앞뒤 0.1초를 버립니다.

### 추가 진짜 음성

| 세트 | 출처 | 수 | 라이선스 | 용도 |
|---|---|---|---|---|
| zx | Zeroth-Korean **train** 분할 중 KDF train 화자 83명의 문장 | 1,500 | CC BY 4.0 | 학습 |
| libri | LibriSpeech dev-clean, dev-other, test-other (영어, 화자 106명) | 3,000 | CC BY 4.0 | 학습 |
| fl_ko | FLEURS ko_kr train | 1,500 | CC BY 4.0 | 학습 |
| ood_ko | FLEURS ko_kr validation + test | 600 | CC BY 4.0 | 점검 전용 (학습에 쓰지 않음) |

- Zeroth-Korean **test**(Eval의 원천)와 KDF dev 화자의 음성은 쓰지 않았습니다. 화자 겹침이 없음을 `verification/audit_checks.py`로 확인했습니다 (zx 화자 83명 전원이 KDF train 화자, Eval·dev 화자 0명).
- 추가 음성은 주최 측과 같은 후처리(`common.trim_bounds` → `common.standardize`)를 거쳤고, 파일마다 합성기 4개 안팎으로 복사본을 만들었습니다. 사용한 파일 목록은 `results/extra_speech_lists/`에 있습니다.
- Zeroth train의 추가 문장을 쓰는 것이 챌린지 취지에 맞지 않는다고 판단하시면 알려 주세요. 그 세트를 빼고 다시 학습하겠습니다.

## 개발 과정 요약 (dev 기준)

- 주최 측 학습 데이터(Vocos 가짜)만으로 학습하면 다른 합성기 12종의 dev EER 평균이 47 %였습니다 (`results/v1/dev.log`).
- 합성기를 늘리면 학습에서 뺀 HiFi-GAN 계열 dev EER이 0–1 %로 내려갔지만, Eval의 BigVGAN은 약 20 %였습니다 (v1, v2).
- 외부 한국어 음성으로 확인하니, 모델이 낯선 녹음 환경의 **진짜** 음성을 가짜 쪽으로 판정하고 있었습니다. 진짜 음성을 넓히고 녹음 환경을 바꿔 가며 학습하자 외부 점검 세트 평균 EER이 3.63 % → 1.1–1.7 %로 내려갔고 (`results/v3/x1.log`, `v3.log`), Eval의 BigVGAN이 4.60 %가 됐습니다.
- 시험했지만 최종에 쓰지 않은 것: 장기 평균 스펙트럼 분류기(`code/spec_branch.py`), 재합성 손실 특징(`code/resyn_probe.py`). 스펙트럼 분기를 넣을지는 Eval 채점 전에 외부 점검 세트로 정했고(넣지 않은 쪽 1.15 % 대 넣은 쪽 1.26 %), 넣지 않았습니다 (`results/v3/final3.json`).

## 결과 검증

- **익명 재채점**: Eval 파일을 무작위 이름으로 복사해 한 폴더에 섞은 뒤, 다른 컴퓨터에서 v3 모델로 다시 채점했습니다. EER unseen 4.60 %, seen 0.00 %로 같고, 파일별 점수의 상관계수는 1.00000입니다 (`verification/verify_local.py`, `verification/scores_recheck.csv`).
- **오류 내역**: EER 지점에서 진짜 457개 중 21개를 가짜로, BigVGAN 457개 중 21개를 진짜로 판정합니다.

## 주최 측에 알리고 싶은 점

오디오 내용을 보지 않는 통계 하나가 Vocos 가짜에 약한 단서가 됩니다. 16비트 표본값 가운데 실제로 쓰인 값의 비율(|x| < 1024 구간)만으로 진짜와 Vocos를 가르면 EER이 dev 33.1 %, Eval 36.0 %입니다(무작위는 50 %). 가짜가 보코더 출력 단계에서 한 번 16비트로 저장된 뒤 음량 정규화를 거치면서 값 간격이 진짜와 달라지기 때문으로 보입니다. BigVGAN에서는 49.9 %라 순위 지표에는 영향이 없고, 이 제출도 이 단서를 쓰지 않습니다 (`verification/audit_checks.py`).

## 재현 절차

```bash
export KDF_ROOT=/workspace/kdf && mkdir -p $KDF_ROOT/code && cp code/* $KDF_ROOT/code/ && cd $KDF_ROOT
git clone https://github.com/JunYoungHur/kdf-challenge
# kdf_eval_v1.zip 을 $KDF_ROOT/data 에 풉니다 (경로 구분자 \ 를 / 로 바꿔서): data/proc/..., data/protocol.csv
pip install vocos speechbrain snac librosa soxr "transformers==4.57.6" "datasets==3.6.0"

python code/make_fakes_ext.py --gens hifigan_t5 sb_hifigan_16 sb_hifigan_22 sb_hifigan_lj encodec_3 encodec_6 encodec_12 encodec_24 \
       dac_16 dac_24 dac_44 mimi snac univnet vocos_enc vocos_enc12 griffinlim --splits train dev      # KDF train/dev 복사본
python code/prep_xreal.py ood_ko zx libri fl_ko                                                      # 추가 진짜 음성
python code/make_fakes_ext.py --gens all --xsets ood_ko                                              # 점검 세트 복사본
python code/make_fakes_ext.py --gens all --xsets zx libri fl_ko --per_file 6                         # 학습용 복사본
bash code/run_v3.sh                                                                                  # 학습 2회 → 점검 세트로 변형 선택 → Eval 채점
```

- `code/run_dev.sh`, `run_dev2.sh`, `run_dev3.sh`, `run_x1.sh`는 dev 실험, `run_final.sh`와 `run_final2.sh`·`run_eval2.sh`는 v1·v2입니다.
- `make_fakes_ext.py`의 `pwg_*` 항목(Parallel WaveGAN 계열)은 가중치를 내려받지 못해 한 번도 쓰이지 않았습니다. `--per_file 6`은 이 이름들까지 포함한 목록에서 6개를 뽑으므로 실제로는 파일당 4개 안팎이 만들어집니다.
- 환경: RTX 5090 32 GB 1장, Python 3.12, torch 2.14.1+cu130, transformers 4.57.6, speechbrain 1.1.2, librosa 0.11.0. 모델 하나의 학습은 25–35분입니다.
- 학습된 가중치(모델당 1.2 GB)는 용량 때문에 저장소에 올리지 않았습니다. 요청하시면 전달하겠습니다. GPU 학습은 비결정적 연산이 있어 재학습 시 수치가 조금 달라질 수 있습니다.

## 출처

진짜 음성은 Zeroth-Korean(CC BY 4.0), 평가셋과 프로토콜은 주최 측 `kdf_eval_v1`입니다. 이 저장소는 주최 측 음성을 다시 배포하지 않으며, 점수 파일과 로그만 포함합니다.
