# Hellcat — 다른 조 챌린지 참가 기록

Speech Recognition Challenge 2026(아주대학교 음성인식)에서 1조(Hellcat)가 다른 조의 챌린지에 참가한 코드와 결과를 조별 폴더로 모았습니다.
폴더마다 README에 **어떤 방법으로 점수를 냈는지**, 규칙을 어떻게 지켰는지, 어떻게 재현하는지를 적었습니다.

| 폴더 | 챌린지 | 과제 | 주 지표 | Hellcat | 주최 측 최고 | 제출 방법 |
|---|---|---|---|---|---|---|
| [team03_trust-your-ears](team03_trust-your-ears/) | 3조 [Trust Your Ears](https://github.com/jhparktime/TURST-YOUR-EARS) | 음성을 듣고 받아쓰기 초안 교정 | Micro CER ↓ | **0.892 %** | 1.280 % | 이슈 (자동 재채점) |
| [team06_tactical-whisper](team06_tactical-whisper/) | 6조 [Speech Challenge 2026](https://github.com/jyj-08/Speech-Challenge-2026) | 무전기 대역 + 강한 잡음 속 영어 인식 | WER ↓ | **24.33 %** | 44.23 % | PR (병합됨) |
| [team08_campusvoice-rt](team08_campusvoice-rt/) | 8조 [CampusVoice-RT](https://github.com/ekgP525/asr-challenge) | 잡음 속 실시간 한국어 인식 (지연 ≤ 1.0 s) | 잡음 평균 CER ↓ | **9.92** | 12.27 | PR |
| [team12_kbo-listen](team12_kbo-listen/) | 12조 [KBO-Listen](https://github.com/jhm991231/kbo-listen) | 야구 중계를 듣고 볼카운트 맞히기 | exact ↑ | **99.5 %** (test) | 93.1 % | 이슈 |
| [team17_kdf](team17_kdf/) | 17조 [KDF](https://github.com/JunYoungHur/kdf-challenge) | 한국어 생성 음성 탐지 (v1, v2) | v1 EER unseen ↓ / v2 최악 미탐지 ↓ | **4.60 % / 2.0 %** | 50.1 % / 85.4 % | 이슈 |
| [ko-eot](ko-eot/) | 김지훈 조 [한국어 말차례 종료 판단](https://github.com/gimghoon/speech_leaderboard) | 사용자가 말을 끝냈는지 판단 (멈춤은 기다리고 끝은 빨리) | Ext-test Lat@5% ↓ | **568 ms** | 718 ms | 코드 제출 (이슈) |
| [speaker-invariance](speaker-invariance/) | 장봉현 조 [Invariant Speaker Attribution](https://github.com/coldbay/speaker-invariance-challenge) | 회의 음성의 화자 귀속을 입력이 흔들려도 일정하게 | Main / Hard 불변 정답률 ↑ | **97.1 % / 91.4 %** (보조 98.6 % / 64.0 %) | 98.6 % / 64.6 % | 이슈 |
| [slu-intent](slu-intent/) | 김민승 조 [Cascade vs Direct](https://github.com/gitminseung/cascade-vs-direct-slu) | 한국어 음성 명령 의도 인식 (60종) | Accuracy ↑ | **0.8849** | 0.8532 | 이슈 |
| [myanmar_speech-translation](myanmar_speech-translation/) | [Myanmar Speech Recognition & Translation](https://github.com/AyeChannPhyo/Speech-Recognition-Challenge) | 미얀마어 인식 + 영어·한국어 번역 | CER ↓ / BLEU ↑ | **0.054 / 영 25.4** | 0.127 / 영 12.6 | PR |
| [k-numasr](k-numasr/) | [K-NumASR](https://github.com/JinsooKim0118/K-NumASR) | 숫자가 든 한국어 인식 | NEM ↑ (값 기준) | **94.7** | 91.1 | PR |

- 점수는 모두 각 조의 채점 코드로 낸 값입니다. 3조(GitHub Actions 자동 재채점)와 12조(test)는 주최 측이 채점해 순위표에 올렸고, 나머지는 우리가 주최 측 코드를 고치지 않고 돌려 채점한 값입니다.
- 순위표 반영 상태는 제출 시점마다 다릅니다. 각 폴더 README 끝에 제출 링크를 적었습니다.
- 주최 측의 음성·정답 데이터와 모델 가중치는 이 저장소에 넣지 않았습니다. 큰 가중치는 README에 받을 곳을 적었습니다.
- 코드 안의 데이터 경로는 `hellcat_data\...` 같은 상대 경로로 바꿔 두었습니다. 실행할 때 자기 환경에 맞게 고치면 됩니다.

## 공통으로 통한 방법

1. **최신 공개 모델을 그대로 써 보기부터.** 대부분의 조가 Whisper 계열이나 작은 모델로 기준점을 잡았습니다. SenseVoiceSmall, Qwen3-ASR, SeamlessM4T v2, XLS-R·WavLM 같은 2024~2026년 공개 모델로 바꾸기만 해도 기준점을 넘는 경우가 많았습니다.
2. **주어진 학습 데이터로 짧게 미세조정.** 거의 모든 조에서 LoRA나 짧은 전체 미세조정으로 큰 폭의 개선이 나왔습니다.
3. **설정은 학습 데이터에서만 고르기.** 평가셋은 채점에만 썼습니다. 평가셋을 여러 번 채점한 경우는 각 README에 횟수와 점수를 숨기지 않고 적었습니다.
