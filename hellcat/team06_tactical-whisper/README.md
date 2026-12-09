# 6조 Tactical Whisper — Hellcat 참가 기록

- 챌린지: [jyj-08/Speech-Challenge-2026](https://github.com/jyj-08/Speech-Challenge-2026)
- 과제: 구형 무전기 대역 제한(1,400 Hz 대역통과, Q 0.707)과 −5~0 dB 가우시안 잡음이 섞인 영어 음성(LibriSpeech)을 받아쓰기
- 정해진 조건: 모델은 `openai/whisper-small` + LoRA 어댑터, 채점은 주최 측 `src/eval_metrics.py`(LibriSpeech `validation[:50]`, 잡음은 실행마다 새로 뽑음)

## 결과

| 시스템 | WER ↓ | CER ↓ |
|---|---|---|
| whisper-small 그대로 (주최 측) | 70.72 % | — |
| 주최 측 LoRA (rank 8, q·v) | 44.23 % | — |
| **Hellcat LoRA (rank 64, 전 층)** | **24.33 %** | **16.12 %** |

잡음이 실행마다 바뀌어 점수가 흔들립니다. 잡음을 새로 뽑아 10번 채점하면 WER 평균 25.30 %(22.43~29.66 %), CER 평균 16.26 %(13.81~19.99 %)입니다(`code/tw_eval_multi.py`).

## 방법

주최 측과 같은 whisper-small인데 오류가 절반 가까이 줄었습니다. 바꾼 것은 세 가지입니다.

1. **LoRA를 크게, 모든 층에.** rank 64, alpha 128, 대상은 `q_proj, k_proj, v_proj, out_proj, fc1, fc2`(인코더와 디코더 모두). 주최 측은 rank 8에 `q_proj, v_proj`만 썼습니다.
2. **평가와 같은 열화를 학습 중에 매번 새로.** 주최 측의 `TacticalAudioDegrader`(`src/preprocess.py`)를 그대로 불러, 학습 발화마다 그때그때 잡음을 입힙니다.
   - 80 %는 SNR −6~1 dB(평가 범위보다 조금 넓게), 20 %는 1~10 dB(덜 심한 잡음)
   - 50 % 확률로 재생 속도 0.9~1.1배
3. **데이터를 충분히.** LibriSpeech `train.100` 전체(약 100시간)로 8 epoch 학습했습니다.

| 학습 설정 | 값 |
|---|---|
| 학습 데이터 | LibriSpeech `train-clean-100`만 |
| 최적화 | AdamW(betas 0.9/0.98), lr 1e-4, 500 step 선형 워밍업 뒤 선형 감소, 배치 10, 8 epoch, bf16 autocast |
| 진행 확인 | LibriSpeech `test-clean` 200발화에 같은 열화를 입힌 고정 세트 |
| GPU | RTX 5090 1장 |

## 규칙 관련

- 채점에 쓰는 `validation` 발화는 학습과 진행 확인 어디에도 쓰지 않았습니다.
- 주최 측 채점 코드와 열화 코드는 고치지 않았습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `code/tw_train.py` | LoRA 학습 (주최 측 열화를 학습 중에 적용) |
| `code/tw_eval_multi.py` | 잡음을 새로 뽑아 N번 채점해 흔들림을 재는 스크립트 |
| `code/run_t100.bat` | 제출 어댑터를 만든 실행 명령 |
| `results/adapter_config.json` | 제출 어댑터 설정 |
| `results/eval_results.json` | 주최 측 `eval_metrics.py` 채점 결과 |

어댑터 가중치(`adapter_model.safetensors`)는 제출 PR에 들어 있습니다:
[p030610/Speech-Challenge-2026 `hellcat` 브랜치의 `submissions/Hellcat/`](https://github.com/p030610/Speech-Challenge-2026/tree/hellcat/submissions/Hellcat)

## 재현

```bash
# 주최 측 저장소를 받아 TW_UPSTREAM으로 지정
export TW_UPSTREAM=Speech-Challenge-2026 TW_OUT=runs
python code/tw_train.py --tag t100b --lr 1e-4 --splits clean:train.100 --epochs 8 --eval_every 2000
# 채점 (주최 측 저장소에서)
python src/eval_metrics.py --checkpoint_dir submissions/Hellcat --metrics wer cer --output_file submissions/Hellcat/eval_results.json
```

## 제출

- PR: [jyj-08/Speech-Challenge-2026#1](https://github.com/jyj-08/Speech-Challenge-2026/pull/1) (병합됨)
