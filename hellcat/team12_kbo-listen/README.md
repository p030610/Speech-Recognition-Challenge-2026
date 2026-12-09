# 12조 KBO-Listen — Hellcat 참가 기록

- 챌린지: [jhm991231/kbo-listen](https://github.com/jhm991231/kbo-listen)
- 과제: 야구 중계 음성(반 이닝, 평균 약 97초)을 듣고, 정해진 질의 시각마다 그 순간의 볼-스트라이크-아웃(B-S-O)을 맞히기. 시각 t의 답은 t까지 들은 음성만으로 내야 합니다.
- 주 지표: exact (B, S, O 세 값이 모두 맞은 질의 비율)

## 결과

| 시스템 | dev exact | test exact | test Easy | test Hard |
|---|---|---|---|---|
| 주최 측 키워드 규칙 (Whisper large-v3) | 78.6 % | 78.1 % | 88.1 % | 71.8 % |
| 주최 측 단어 태깅 (Qwen3-ASR / Whisper) | 93.1 % | 93.1 % | — | — |
| 주최 측 참고: 대본을 그대로 넣었을 때 | 99.2 % | 99.5 % | 99.8 % | 99.3 % |
| **Hellcat** | **99.58 %** | **99.5 %** | 99.6 % | 99.4 % |

test 점수는 주최 측이 채점해 순위표에 올린 값입니다. 받아쓰기가 완벽할 때의 상한(대본 그대로)과 같은 수준입니다.

## 방법

주최 측 방법은 "음성 → 받아쓰기 → 키워드나 태거로 판정 찾기 → 상태머신"의 여러 단계였습니다. 단계마다 오류가 쌓이고, 특히 ASR이 단어 끝 시각을 잘못 찍으면 판정이 질의보다 늦게 들어갑니다. Hellcat은 **음성 인식 모델이 받아쓰기와 판정 표시를 한 번에 쓰도록** 바꿨습니다.

1. **질의 시각으로 음성을 자릅니다.** 질의는 항상 발화가 끝난 뒤의 쉼에 놓입니다. 그래서 (이전 질의, 이번 질의] 구간을 한 조각으로 자르면 조각 안에는 완결된 발화만 들어 있고, 시각 t의 답은 t까지의 조각만으로 정해집니다.
2. **조각마다 "받아쓰기 + 행동 코드"를 정답으로 만듭니다.** 판정이 있는 발화 뒤에 코드를 붙입니다.
   - `[B]` 볼, `[S]` 스트라이크, `[F]` 파울, `[W]` 볼넷, `[P0]`~`[P3]` 인플레이(그 뒤 아웃 수), `[Cbs]` 카운트 언급, `[Oo]` 아웃 언급, `[NB]` 새 타자
   - 코드는 주최 측 라벨 함수(`kbolisten/events.py`)를 train 대본과 공개 경기 기록에 그대로 적용해 만들었습니다. 사람이 단 라벨은 없습니다.
3. **Qwen3-ASR-1.7B를 이 정답으로 미세조정합니다.** train 2,000클립 전체, 2 epoch, lr 2e-5, 배치 4 × 누적 4, 20초 넘는 조각 제외. 학습은 Qwen 공식 미세조정 스크립트(`Qwen3-ASR/finetuning/qwen3_asr_sft.py`)를 그대로 썼습니다.
4. **추론:** dev·test 조각을 받아써서 코드만 읽고, 주최 측 상태머신(`kbolisten/state_machine.py`)에 넣어 질의마다 B-S-O를 냅니다.

모델이 "배트가 허공을 가릅니다" 같은 묘사를 듣고 곧바로 `[S]`를 쓰도록 배우기 때문에, 키워드가 없는 판정과 해설위원의 방해 코멘트를 함께 처리합니다. 단어 시각 정렬도 필요 없습니다.

## 규칙 관련

- 질의 시각 t의 답은 t까지의 음성 조각만으로 냅니다.
- test 음성에 사람이 라벨을 붙이지 않았고, test로 학습하지 않았습니다. test 메타 정보(투구 수 등)는 추론에 쓰지 않았습니다.
- 외부 데이터: train·dev 경기의 공개 기록([slothman3878/kbo_playbyplay](https://huggingface.co/datasets/slothman3878/kbo_playbyplay), 2023~2025 시즌)을 라벨을 만드는 데만 썼습니다. test 경기인 2026 시즌 기록은 받지도 않았습니다(`build_events.py`에서 막아 둠).

## 파일

| 파일 | 내용 |
|---|---|
| `code/build_events.py` | 공개 경기 기록에서 train·dev 투구별 이벤트 재구성 (주최 측 절차와 같음, 2026 시즌 제외) |
| `code/kbo_prep.py` | 질의 시각으로 음성 자르기, 조각별 "받아쓰기 + 코드" 정답 만들기 |
| `code/kbo_ft.py` | Qwen3-ASR-1.7B 미세조정과 조각 받아쓰기 |
| `code/kbo_eval.py` | 코드 → 상태머신 → B-S-O, dev 채점과 test 제출 파일 만들기 |
| `code/run_pilot.sh`, `run_full.sh` | 200클립 시험 실행, 전체 실행 |
| `results/pred_test.json` | 제출한 test 예측 (400클립, 질의 6,564개) |
| `results/full.log` | 전체 실행 기록 (dev 점수 포함) |

## 재현

```bash
export KBO_ROOT=/workspace/kbo          # kbo-listen 저장소와 데이터가 있는 곳
python code/build_events.py labels_train_dev.jsonl kbo-listen/dataset/train/meta.jsonl kbo-listen/dataset/dev/meta.jsonl
python code/kbo_prep.py
bash code/run_full.sh                   # 학습 → dev·test 받아쓰기 → dev 채점 → test 예측 파일
```

## 제출

- 이슈: [jhm991231/kbo-listen#1](https://github.com/jhm991231/kbo-listen/issues/1)
