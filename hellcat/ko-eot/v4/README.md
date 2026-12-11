# Hellcat SmartTurn+KoEnding: eot-bench 어댑터 (리더보드 v4)

리더보드가 v4로 바뀌면서 순위가 eot-bench 평가기(`gimghoon/eot-bench`, `ko-extras`)의 Validation(eot-bench ko 377개 말차례)으로 정해지게 됐습니다. 그래서 같은 판단기를 eot-bench의 pointwise 어댑터로 옮겼습니다. 결합 방식과 숫자는 v3 제출(상위 폴더 `detector.py`)과 같고, 이번에 새로 고른 값은 없습니다.

## 결과 (eot-bench `compute-metrics` 그대로, Validation = ko 377개)

| 모델 | Lat@5% | Lat@10% | 2% 예산 지연 | AUC |
|---|---|---|---|---|
| **Hellcat SmartTurn+KoEnding (이 어댑터)** | **516 ms** | **324 ms** | 742 ms | 0.964 |
| Smart Turn KO v4 (fine-tuned), 리더보드 값 | 691 ms | 534 ms | | |
| SmartTurn v3.2, 리더보드 값 | 734 ms | 586 ms | | |

- 5% 예산의 운영점은 threshold 0.43, action_delay 0.4 s, timeout 1.5 s입니다. 실제 끊음 비율은 5.0%입니다.
- 같은 결합을 평가기 내부의 침묵 시간(`silence_dur`)으로 계산하면 495 ms가 나옵니다. 어댑터는 이 값을 받지 않습니다. 그래서 오디오에서 침묵을 직접 재고, 그 때문에 21 ms가 늘었습니다. 두 방식의 점수 상관은 0.993입니다.
- Test(AI 라벨 400개) 결과는 실행 중이며 나오는 대로 추가합니다.

## 방법

평가기가 격자 시점마다 넘기는 입력은 그 시점까지의 오디오와 대화 기록입니다. 대화 기록에는 전사 지연 0.5 s 뒤에 보이는 사용자 단어가 들어 있습니다. 판단기는 여기서 세 가지 신호를 뽑아 더합니다.

1. **소리:** Smart Turn v3.2가 마지막 8 s를 보고 낸 확률입니다.
2. **말끝:** 쉼 직전 사용자 말의 끝을 `ko_endings.classify`(상위 폴더와 같은 규칙표)로 분류합니다. 다음 둘 중 높은 쪽을 씁니다.
   - (a) 쉼 직전 12 s를 SenseVoice-Small로 받아 적은 글
   - (b) 대화 기록에 보이는 사용자 단어. 단, (b)가 "끝나지 않은 말"로 분류되면 (a)만 씁니다.
3. **침묵:** 쉼이 이어진 시간입니다. 평가기가 pointwise 어댑터에 넘기지 않기 때문에, 마지막 2 s를 Silero VAD(32 ms 창, 확률 0.5 미만이면 비음성)로 직접 잽니다. 1.5 s가 지나면 더 늘리지 않습니다.

```
z = 0.5·logit(소리) + 2.0·말끝 등급 + 4.0·min(침묵 초, 1.5)
p = sigmoid((z − 4) / 4)
```

- **채점 방식:** `score_point`를 두지 않았으므로 평가기는 구간의 모든 시점 점수로 채점합니다. 정책 지표는 처음 기준을 넘는 시점을 씁니다.
- **과거 정보만 사용:** 지금 시점 이후의 오디오나 정답은 쓰지 않습니다.

## 실행

eot-bench(`ko-extras`) 저장소 루트에서 이 폴더를 `PYTHONPATH`에 넣고 실행합니다. CPU만으로 돌아가며, 377개에 약 30분 걸립니다.

```bash
pip install -e . && pip install -r <이 폴더>/requirements.txt
PYTHONPATH=<이 폴더> eot-harness predict --path livekit/eot-bench-data --name ko --split validation \
    --adapter hellcat_ko_eot_adapter:HellcatKoEotAdapter --output-dir output --batch-size 32
eot-harness compute-metrics \
    --predictions output/livekit__eot-bench-data__validation__min_silence_100ms/ko/<run>/predictions.parquet \
    --output-dir output/livekit__eot-bench-data__validation__min_silence_100ms/ko/<run>/metrics
# Test
PYTHONPATH=<이 폴더> eot-harness predict --path gimghoon/ko-eot-bench-test --name ko --split test \
    --adapter hellcat_ko_eot_adapter:HellcatKoEotAdapter --output-dir output --batch-size 32
```

처음 실행할 때 모델 세 개를 Hugging Face에서 받습니다.

## 외부 모델과 선택 내역

| 이름 | 쓰임 | 출처 | 이용 조건 |
|---|---|---|---|
| Smart Turn v3.2 (`smart-turn-v3.2-gpu.onnx`) | 소리 확률 | pipecat-ai/smart-turn-v3 | BSD-2-Clause |
| SenseVoice-Small ONNX int8 | 한국어 받아쓰기 | csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 | FunASR Model License |
| Silero VAD (`onnx/model.onnx`) | 침묵 길이 | onnx-community/silero-vad | MIT |

- **LiveKit 모델은 쓰지 않았습니다.** LiveKit Turn Detector(-mini 포함)의 모델 라이선스는 LiveKit Agents 안에서만 쓰도록 정하고 있습니다.
- **학습한 것은 없습니다.**
- **결합 숫자는 그대로입니다.** 0.5, 2.0, 4.0, 1.5와 말끝 등급은 v3 때 예전 Ext-dev(절반)에서 고른 값 그대로입니다. v4 Validation과 Test 결과를 보고 바꾼 것은 없습니다.
- **v3와 다른 점은 두 가지입니다.**
  - 침묵 시간을 평가기에서 받지 않고 VAD로 잽니다. 이는 v4 평가기의 입력 방식 때문입니다.
  - 평가기가 주는 사용자 단어를 말끝 판단에 함께 씁니다.
- **Validation에서 고른 것이 하나 있습니다(밝혀 둡니다).** 말끝 판단에 쓸 글을 세 가지로 바꿔 가며 Validation 377개에서 평가기 내부 침묵 시간으로 쟀고, 가장 좋은 (c)를 골랐습니다. 그래서 위 Validation 점수는 그만큼 유리하게 나왔을 수 있습니다.

  | 말끝 판단에 쓴 글 | Lat@5% |
  |---|---|
  | (a) SenseVoice만 | 546 ms |
  | (b) 평가기 단어만 | 503 ms |
  | (c) 둘 중 높은 쪽 | 495 ms |
