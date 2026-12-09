# K-NumASR — Hellcat 참가 기록

- 챌린지: [JinsooKim0118/K-NumASR](https://github.com/JinsooKim0118/K-NumASR)
- 과제: 전화번호, 계좌번호, 금액, 날짜·시간, 고유어 수량처럼 **숫자가 든 한국어 발화**를 받아쓰기. 숫자 한 자리만 틀려도 실패로 봅니다.
- 평가셋: 주최 측 합성 음성 300발화(5개 유형 × 60) + FLEURS ko dev·test 중 숫자가 든 136발화
- 주 지표: NEM (값 기준). 받아쓴 숫자의 **값**이 정답과 같으면 맞은 것으로 봅니다. 주최 측이 2026-12-08에 표기 기준(NEM_strict)에서 값 기준으로 바꿨습니다.

## 결과 (주최 측 `scripts/evaluate.py`, 값 기준 NEM)

| 시스템 | NEM ↑ | 합성 | FLEURS | 전화번호 | 계좌번호 | 금액 | 날짜·시간 | 고유어 | CER ↓ |
|---|---|---|---|---|---|---|---|---|---|
| 주최 측 최고: whisper-large-v3-turbo + NumPrompt + K-ITN | 91.1 | 88.7 | 96.3 | 71.7 | 76.7 | 98.3 | 98.3 | 98.3 | 4.9 |
| **Hellcat + K-ITN** | **94.7** | **94.3** | 95.6 | **91.7** | **83.3** | 96.7 | **100.0** | **100.0** | **4.5** |

가장 크게 오른 곳은 전화번호(71.7 → 91.7)와 계좌번호(76.7 → 83.3)입니다. 긴 숫자열을 한 자리씩 읽는 유형입니다.

## 방법

주최 측은 Whisper 계열에 숫자 힌트 프롬프트(NumPrompt)와 숫자 변환 후처리(K-ITN)를 붙였습니다. Hellcat은 **숫자 읽기를 직접 가르쳤습니다.** 벤치마크 문장을 하나도 쓰지 않은 채, 숫자가 든 문장을 직접 만들고 TTS로 읽혀서 Qwen3-ASR을 미세조정했습니다.

### 1. 학습 문장 만들기 (`code/gen_text.py`)

- 우리가 만든 문장 틀(이름, 은행, 물건, 장소 등)에 숫자를 넣어 4,200문장을 만들었습니다. 벤치마크보다 숫자 유형을 넓게 잡았습니다.
- 문장마다 정답(쓰기형, 예: `010-1234-5678`, `35,000원`)과 TTS 입력(읽기형, 예: `공일공 일이삼사 오육칠팔`, `삼만 오천 원`)을 함께 만듭니다. 읽기형은 주최 측 숫자 읽기 규칙(`knumasr/korean_numbers.py`)을 그대로 썼습니다.
- 벤치마크 문장과 똑같은 문장은 버렸습니다.

### 2. TTS로 읽히기 (`code/synth.py`)

- 공개 TTS 세 개로 나눠 읽혔습니다: Qwen3-TTS 50 %, XTTS-v2 30 %, MMS-TTS 20 %.
- 목소리 복제용 참조 음성은 Zeroth Korean 화자들의 녹음입니다.

### 3. 잘못 읽은 음성 거르기 (`code/readback.py`, `code/prep_train.py`)

- TTS가 숫자를 엉뚱하게 읽으면 틀린 것을 가르치게 됩니다. 그래서 원래 Qwen3-ASR로 다시 받아써서, 읽기형 문장과의 CER이 0.25를 넘는 음성은 뺐습니다.
- 남은 합성 음성 3,268개에 FLEURS ko **train** 2,080개를 더해 학습 데이터 5,348개를 만들었습니다. FLEURS는 실제 사람 목소리라서 합성 음성에만 맞춰지는 것을 막습니다.
- 진행 확인용으로 합성 문장 5 %와 FLEURS train 중 숫자가 든 120문장을 따로 떼어 두었습니다.

### 4. Qwen3-ASR-1.7B LoRA 미세조정 (`code/train_lora.py`)

| 설정 | 값 |
|---|---|
| 학습 대상 | 언어 모델 부분만 (음성 인코더는 고정) |
| LoRA | rank 32, alpha 64, dropout 0.05, 어텐션 q·k·v·o + MLP gate·up·down |
| 최적화 | lr 2e-4, 배치 4 × 누적 4, 3 epoch(951 step), 16초 넘는 음성 제외, 30 % 확률로 재생 속도 변형 |
| 출력 형식 | Qwen3-ASR 공식 형식(`language Korean<asr_text>` + 전사) |
| GPU | 12 GB급 GPU 1장 (사용 메모리 약 7 GB) |

학습 뒤 LoRA를 합쳐 일반 체크포인트로 저장했습니다. 표의 `+ K-ITN`은 주최 측 채점 코드가 숫자 변환 후처리를 붙여 함께 계산한 줄입니다.

## 규칙 관련

- 벤치마크의 음성과 정답, FLEURS dev·test는 학습에 쓰지 않았습니다.
- 학습 문장은 우리가 만든 틀에서 나왔고, 벤치마크와 같은 문장은 걸러 냈습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `code/gen_text.py` | 숫자가 든 학습 문장 만들기 (쓰기형 + 읽기형) |
| `code/synth.py`, `synth_all.bat` | TTS 세 개로 읽히기 |
| `code/readback.py`, `prep_train.py` | 다시 받아쓰기로 거르기, 학습·검증 목록 만들기 |
| `code/train_lora.py`, `train_v1.bat` | Qwen3-ASR LoRA 학습 (12 GB GPU용) |
| `code/run_qwen_asr.py` | 받아쓰기 실행, 주최 측 예측 형식으로 저장 |
| `code/eval_dev.py` | 우리 검증 세트에서 주최 측 지표로 채점 |
| `results/Hellcat.jsonl`, `Hellcat.info.json` | 제출한 예측 (436발화) |
| `results/leaderboard.md`, `.csv` | 주최 측 채점 코드로 다시 만든 순위표 (값 기준) |
| `logs/train_v2.log` | 학습 기록 |

## 제출

- PR: [JinsooKim0118/K-NumASR#1](https://github.com/JinsooKim0118/K-NumASR/pull/1) — 처음에는 이전 지표(NEM 89.9)로 냈고, 주최 측 지표가 바뀐 뒤 같은 예측을 값 기준으로 다시 채점해 갱신했습니다.
