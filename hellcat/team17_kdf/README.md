# 17조 KDF — Hellcat 참가 기록

- 챌린지: [JunYoungHur/kdf-challenge](https://github.com/JunYoungHur/kdf-challenge)
- 과제: 한국어 음성이 사람 목소리인지, 기계가 만든 목소리인지 가려내기. 핵심은 **학습 때 보지 못한 생성기**에서도 잡아내는 것입니다.
- 이 챌린지는 중간(v1)과 기말(v2)의 과제 정의가 달라서 폴더를 나눴습니다.

| 버전 | 가짜의 정의 | 주 지표 | 주최 측 기준 | **Hellcat** | 폴더 |
|---|---|---|---|---|---|
| v1 (중간) | 진짜 녹음을 보코더로 다시 합성한 것 (처음 보는 보코더: BigVGAN) | EER unseen ↓ | AASIST 그대로 50.11 % | **4.60 %** | [v1/](v1/) |
| v2 (기말) | TTS·음성 변환 시스템 5종의 출력, 하나씩 빼고 학습 | 가장 못 잡는 생성기의 미탐지율 ↓ | XLS-R 미세조정 85.4 % | **2.0 %** | [v2/](v2/) |

## 두 버전에서 통한 방법

- **자기지도 음성 모델(XLS-R 300M, WavLM-large)을 바탕으로** 했습니다. 위조 음성 탐지 데이터로 미리 학습된 모델은 쓰지 않았습니다.
- **v1은 모델 전체를 미세조정했고, v2는 모델을 고정했습니다.** v2에서는 낮은 층 출력의 평균·표준편차 위에 선형 분류기만 얹은 것으로 충분했습니다.
- **처음 보는 생성기를 흉내 내어 설정을 골랐습니다.** v1은 공개 보코더·코덱 18종으로 가짜를 직접 만들어 학습했고, v2는 생성기 하나를 뺀 채로 학습·검증하는 주최 측 방식을 dev에서 그대로 재현해 설정을 골랐습니다.

## 제출

- v1 이슈: [JunYoungHur/kdf-challenge#1](https://github.com/JunYoungHur/kdf-challenge/issues/1)
- v2 이슈: [JunYoungHur/kdf-challenge#2](https://github.com/JunYoungHur/kdf-challenge/issues/2)
