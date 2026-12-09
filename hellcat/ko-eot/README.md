# Hellcat 말차례 종료 판단기: Smart Turn + 한국어 종결어미 규칙

"한국어 말차례 종료 판단 리더보드"([gimghoon/speech_leaderboard](https://github.com/gimghoon/speech_leaderboard)) 제출용 코드입니다.
소리만 보는 모델(Smart Turn v3.2)에 **"방금 무슨 말로 끝났는가"** 를 더했습니다. 새로 학습한 것은 없습니다.

## 결과 (운영자 평가기 그대로 사용, 리더보드 저장소 커밋 `41942fe`)

| 모델 | 세트 | Lat@5% [95% CI] | Lat@10% | FCR@300ms | FCR@600ms | Fixed (Ext-dev에서 고른 규칙) |
|---|---|---|---|---|---|---|
| **Hellcat (이 저장소)** | Ext-dev | 409ms [306, 598] | 324ms | 12.2% | 2.6% | θ 0.39, d 0.2초, T 2.0초 |
| **Hellcat (이 저장소)** | **Ext-test** | **568ms [404, 724]** | 386ms | 16.1% | 4.8% | 429ms / FCR 10.8% |
| Smart Turn v3.2 (G1), 직접 다시 실행 | Ext-dev | 737ms [608, 816] | 594ms | 26.0% | 9.7% | θ 0.91, d 0.6초, T 1.5초 |
| Smart Turn v3.2 (G1), 직접 다시 실행 | Ext-test | 723ms [546, 832] | 540ms | 21.0% | 8.6% | 749ms / FCR 5.9% |
| Smart Turn K1, 운영자 점수 파일로 다시 채점 | Ext-dev | 735ms [523, 820] | 485ms | 25.5% | 7.1% | θ 0.71, d 0.6초, T 1.5초 |
| Smart Turn K1, 운영자 점수 파일로 다시 채점 | Ext-test | 718ms [537, 814] | 527ms | 23.7% | 8.1% | 797ms / FCR 5.9% |
| 침묵 규칙 (R1), 직접 다시 채점 | Ext-dev | 1000ms [700, 1100] | 700ms | 57.7% | 14.3% | 대기 1.0초 |
| 침묵 규칙 (R1), 직접 다시 채점 | Ext-test | 800ms [700, 1200] | 700ms | 59.7% | 16.1% | 1000ms / FCR 2.7% |

- 짝지은 bootstrap(운영자 `evaluator.score --compare`): Ext-test에서 Hellcat이 K1보다 나을 확률은 Lat@5% 98.6%, Lat@10% 99.4%, FCR@300ms 99.2%, FCR@600ms 100%입니다.
- K1 가중치는 공개되어 있지 않아 직접 돌리지 못했습니다. 운영자 저장소의 `scores/k1/ext_ko.jsonl`을 그대로 다시 채점했습니다.
- 채점 결과 파일은 `reports/`에 있습니다(운영자 `evaluator.score`가 쓴 JSON 그대로).

## 방법

침묵 구간 안에서 평가기가 부를 때마다 세 가지를 더합니다.

1. **소리**: Smart Turn v3.2(CPU int8)가 마지막 8초를 보고 낸 확률. 운영자 기준선(`baselines/smart_turn.py`)과 같은 계산입니다.
2. **말의 끝**: 침묵 직전까지의 음성(마지막 12초)을 SenseVoice-Small로 받아 적고, 그 끝이 어떤 말로 끝났는지 규칙으로 나눕니다(`ko_endings.py`).
   받아 적은 글은 한 침묵 구간 안에서 바뀌지 않으므로 침묵마다 한 번만 계산합니다.
3. **침묵 길이**: 평가기가 알려 주는 침묵 경과 시간. 조용한 시간이 길수록 점수가 조금씩 올라갑니다.

```
z = 0.5 × logit(소리 확률) + 2.0 × (말끝 등급) + 4.0 × min(침묵 초, 1.5)
p = sigmoid((z − 4) / 4)
```

말끝 등급 (`ko_endings.py`, 한국어 문법의 종결어미/연결어미 구분을 그대로 옮긴 규칙):

| 분류 | 예 | 등급 |
|---|---|---|
| 격식 종결 | -습니다, -ㅂ니다, -십시오 | +2 |
| 질문·요청 | -까요, -나요, -죠, -주세요, -ㄹ게요, -ㄴ가요 | +2 |
| 그 밖의 -요 종결 | 했어요, 같아요, 1775요 | +1 |
| 말을 잇기 쉬운 종결 | -는데요, -거든요 | −1 |
| 이어질 말이 남은 공손한 끝 | -고요/-구요, 안녕하세요, 말씀드릴게요 | −2 |
| 끝나지 않은 말 | 연결어미, 조사, 머뭇거림, 명사·숫자로 끝남, 받아 적힌 것이 없음 | −2 |

과거 음성만 씁니다. `predict`에 들어온 음성에서 지금까지 들은 침묵 부분을 떼고 받아 적습니다.

## 외부 모델과 자료

| 이름 | 쓰임 | 출처 | 이용 조건 |
|---|---|---|---|
| Smart Turn v3.2 (`smart-turn-v3.2-cpu.onnx`) | 소리 확률 | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) | BSD-2-Clause |
| SenseVoice-Small (ONNX int8) | 한국어 받아쓰기 | 원본 [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall), ONNX 변환본 [csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) | FunASR Model Open Source License (출처·저자 표기 조건, [원문](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)) |
| sherpa-onnx | SenseVoice 실행기 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 |
| eot-bench-data `ko` (Ext-dev / Ext-test) | 평가 전용 | [livekit/eot-bench-data](https://huggingface.co/datasets/livekit/eot-bench-data) | CC BY 4.0 |

- **학습한 것이 없습니다.** 두 모델은 공개된 가중치를 그대로 쓰고, 말끝 판단은 사람이 쓴 규칙표입니다. 학습 데이터도 쓰지 않았습니다.
- Ext-dev / Ext-test의 음성과 정답, eot-bench의 다른 언어 자료 모두 학습에 쓰지 않았습니다.
- 모델 가중치는 이 저장소에 넣지 않았고 실행할 때 Hugging Face에서 내려받습니다(약 240MB).

## Ext-dev에서 고른 것

Ext-test는 아래 어느 것에도 쓰지 않았습니다.

1. **결합 숫자 4개**: 소리 가중치 0.5, 말끝 가중치 2.0, 침묵 1초당 가산 4.0, 가산 상한 1.5초. Ext-dev Lat@5%가 고르게 좋은 구간의 가운데 값을 골랐습니다(주변 값들은 410~500ms).
2. **말끝 등급의 순서**(+2, +1, −1, −2): 문법 지식으로 순서를 정하고, 세 가지 후보 배치 중 Ext-dev Lat@5%가 좋은 것을 골랐습니다.
3. **규칙 다듬기**: Ext-dev에서 잘못 판단한 예를 보고(운영자 문서가 허용한 오류 분석) 일반 규칙 세 가지를 고쳤습니다.
   - 종결어미 없이 물음표만 붙은 끝은 믿지 않음(받아쓰기가 끊긴 말에도 물음표를 붙임)
   - "제가요", "저는요"처럼 주제어에 "요"만 붙은 끝은 끝나지 않은 말로 봄
   - 끝이 "감사"로 잘려 받아 적힌 것은 "감사합니다"로 봄
   - 인사말("안녕하세요")이 조금 틀리게 받아 적혀도 알아보게 함
   - "-가요"는 앞 글자에 ㄴ 받침이 있을 때만(인가요, 건가요) 질문으로 봄

   특정 문장이나 화자를 외우는 규칙은 넣지 않았습니다.
4. **Fixed 규칙**: Ext-dev Lat@5% 규칙 θ 0.39, d 0.2초, T 2.0초.

출력 눈금 맞춤(`Z0`, `TAU` = 4, 4)은 점수가 0~1에 고르게 퍼지도록 정한 값이고 따로 고르지 않았습니다.

**Ext-dev 점수가 얼마나 낙관적인지:** Ext-dev를 무작위로 반씩 나눠(40번) 한쪽에서 결합 숫자를 고르고 다른 쪽에서 재면 Lat@5%가 평균 452ms였습니다(같은 절반에서 Smart Turn은 689ms). 전체 Ext-dev의 409ms보다 40ms쯤 나쁩니다. 규칙 다듬기는 Ext-dev 전체를 보고 했으므로 이 추정에도 낙관이 조금 남아 있습니다.

**해 보고 뺀 것 (모두 Ext-dev에서만 확인):**
- 말끝 정보 없이 소리 + 침묵 길이만: 799ms (Smart Turn 단독 737ms보다 나쁨)
- 침묵 길이 가산 없이 소리 + 말끝만: 484ms
- 소리 모델 없이 말끝 + 침묵 길이만: 528ms
- 종결어미 뒤에 붙는 부사("해주세요 그러면", "돼요 이제")를 떼고 다시 판단하는 규칙: 반 나누기 추정 426~438ms로 조금 좋았지만 차이가 작아 넣지 않음
- Smart Turn 확률을 여러 질의에 걸쳐 평균하기: 차이 없음
- 받아쓰기 입력 뒤에 무음 덧붙이기, 침묵 0.2초 뒤에 다시 받아쓰기, SenseVoice float32 모델: 일부(55개 구간)만 비교했고 차이가 없어 가장 가벼운 설정을 씀

## Ext-test 채점 횟수

- 이 판단기의 Ext-test 채점: **1회** (최종 설정 하나만, 결과를 본 뒤 바꾼 것 없음).
- 기준선 세 개(Smart Turn v3.2, K1, 침묵 규칙)는 비교표를 만들려고 Ext-test에서 한 번씩 채점했습니다. 판단기 설정을 모두 정한 뒤였습니다.

## 실행 시간

- CPU만 사용. Ext-ko 377개(음성 3,576초, 질의 7,158번)를 도는 데 계산 시간 448초, RTF 0.125, 질의당 평균 63ms였습니다(Intel i5-14600KF, 스레드 4개, 같은 PC에서 다른 작업이 돌고 있었음). Colab에서는 재 보지 않았습니다.
- 침묵마다 받아쓰기 1번(약 0.13초), 질의마다 Smart Turn 1번(약 0.03초).

## 다시 돌리는 방법

```bash
git clone https://github.com/gimghoon/speech_leaderboard.git && cd speech_leaderboard
pip install -r requirements.txt -r /path/to/hellcat_eot/requirements.txt
python tools/fetch_ext_ko.py data/ext_ko && python tools/split_ext_ko.py data/ext_ko

# 1) 377개 전체를 한 번 실행
python -m evaluator.run --detector /path/to/hellcat_eot/detector.py:HellcatEOT \
    --annotations data/ext_ko/annotations.jsonl --audio-dir data/ext_ko/audio --out scores/hellcat/ext_ko.jsonl
# 2) Ext-dev에서 규칙 고르기
python -m evaluator.score --annotations data/ext_ko/dev.jsonl --scores scores/hellcat/ext_ko.jsonl \
    --dataset ext_dev --name "Hellcat SmartTurn+KoEnding" --out reports/hellcat__ext_dev.json
# 3) 그 규칙을 Ext-test에 Fixed로 적용
python -m evaluator.score --annotations data/ext_ko/test.jsonl --scores scores/hellcat/ext_ko.jsonl \
    --dataset ext_test --name "Hellcat SmartTurn+KoEnding" --fixed 0.39,0.2,2.0 \
    --compare scores/k1/ext_ko.jsonl --out reports/hellcat__ext_test.json
```

`bash reproduce.sh /path/to/speech_leaderboard`도 같은 일을 합니다. 규칙 자체 점검: `python test_ko_endings.py`.

## 파일

```
detector.py          HellcatEOT (evaluator/api.py의 Detector 구현)
ko_endings.py        한국어 말끝 분류 규칙
test_ko_endings.py   규칙 자체 점검
requirements.txt     필요한 패키지
reproduce.sh         위 명령 모음
reports/             운영자 evaluator.score가 쓴 결과 JSON (Hellcat과 다시 돌린 기준선)
scores/hellcat/      운영자 evaluator.run이 쓴 점수 파일
SUBMISSION.md        제출 글 초안
```

## 한계와 주의

- **Fixed 규칙은 Ext-test에서 목표를 넘습니다.** Ext-dev에서 고른 규칙(θ 0.39, d 0.2초, T 2.0초)을 Ext-test에 그대로 쓰면 지연 429ms에 FCR 10.8%로, 목표 5%의 두 배입니다(기준선들은 5.9%). 대표 점수 568ms는 Ext-test 안에서 규칙을 다시 훑어 얻는 값이라 이 점이 드러나지 않습니다.
- Ext-dev는 189개뿐이라 Lat@5% 신뢰구간이 넓습니다. 결합 숫자와 규칙을 Ext-dev에서 골랐으므로 Ext-dev 점수(409ms)는 낙관적이고, Ext-test(568ms)와 160ms 차이가 납니다.
- Ext-test 신뢰구간 [404, 724]는 K1의 [537, 814]와 겹칩니다. 짝지은 bootstrap으로는 98.6%입니다.
- 업무 통화(존댓말)에 맞춘 규칙입니다. 반말, 사투리, 명사로 끝나는 짧은 대답은 말끝 규칙이 잡지 못하고 소리 모델에 기대게 됩니다.
- "~거든요.", "~했어요." 뒤에 말을 덧붙이는 경우처럼 문장은 끝났지만 차례는 안 끝난 멈춤은 여전히 틀립니다.
- 받아쓰기가 마지막 음절을 빠뜨리면("주세요" → "주") 끝나지 않은 말로 잘못 봅니다.
- 긴 멈춤(1초 이상)은 Ext에 거의 없어서 확인하지 못했습니다. Synth-Diag는 돌려 보지 않았습니다.
- SenseVoice의 학습 자료는 공개되어 있지 않습니다. 이용 조건은 표준 공개 라이선스가 아니라 FunASR 모델 라이선스입니다.
