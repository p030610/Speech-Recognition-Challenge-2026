# 8조 CampusVoice-RT — Hellcat 참가 기록

- 챌린지: [ekgP525/asr-challenge](https://github.com/ekgP525/asr-challenge)
- 과제: 캠퍼스 소음이 섞인 한국어 음성을 0.5초 청크로 받아 실시간으로 받아쓰기. 말이 끝났는지(끝 판정)도 직접 판단합니다.
- 순위 기준: 잡음 4조건(20/10/5/0 dB)의 평균 CER. 단, 조건마다 최종 지연 p90이 1.0초 이하여야 순위에 들어갑니다(기준 GPU는 NVIDIA L4).

## 결과

| 시스템 | 인식기 | 잡음 평균 CER ↓ | p90 최종 지연 (최대) | 측정 GPU |
|---|---|---|---|---|
| W6 (주최 측 순위표 1위) | `ekgP115/campusvoice-rt-w4-turbo` | 12.27 | 0.842 s | L4 |
| W7b (주최 측 결과 파일, 순위표 반영 전) | 같은 Whisper + 학습된 말 끝 분류기 | 9.03 | 0.971 s | L4 |
| H2 | SenseVoiceSmall (학습 없음) | 11.10 | 0.848 s | RTX 5090 |
| H4 | SenseVoiceSmall 미세조정 | 9.92 | 0.887 s | RTX 5090 |
| H5 | H4와 같음, 지연 여유를 더 둔 판 | 10.05 | 0.865 s | RTX 5090 |
| **H14** | SenseVoice 미세조정(중간 결과) + Whisper turbo 미세조정(최종 전사) | **8.16** | 0.981 s | RTX 5090 |

H14의 조건별 CER은 clean 2.62, 20 dB 3.26, 10 dB 5.54, 5 dB 8.33, 0 dB 15.51입니다.

**측정 GPU:** 지연은 L4가 아니라 RTX 5090에서 단독 실행으로 쟀습니다. L4에서 재면 느려질 수 있습니다. H14는 20 dB에서 p90 여유가 19 ms뿐이라 L4에서 1.0초를 넘을 수 있습니다.

## 방법

### 0. H14: 최종 전사는 미세조정한 Whisper가 한 번 더 듣고 씁니다

주최 측이 학습된 말 끝 분류기를 붙인 W7b(9.03)를 내서 H4(9.92)를 앞섰습니다. 이를 되찾으려고 다음 두 가지를 더했습니다.

- **최종 전사:** 끝 판정이 나면 버퍼 전체를 Whisper large-v3-turbo에 한 번 넣어 최종 텍스트를 씁니다(faster-whisper, CTranslate2 float16, greedy).
  - 중간 결과와 끝 판정은 그대로 빠른 SenseVoice가 맡습니다. Whisper는 발화마다 한 번만 돌고, RTX 5090에서 약 75 ms 걸립니다.
- **Whisper 미세조정:** 주최 측 학습셋 `train.jsonl`(34.1시간)로 2 epoch, lr 1e-5로 학습했습니다. RTX 5090에서 약 25분 걸렸습니다.
  - 주최 측 `whisper_sft.py`는 Transformers 5.x에서 가중치를 float16으로 읽어 손실이 NaN이 됩니다. 그래서 float32로 읽도록 한 줄 바꾼 사본으로 돌렸습니다(`scripts/hellcat_whisper_ft.sh`).
- **dev에서 고른 인식기:** FLEURS **dev** 5조건에서 Whisper가 모든 조건에서 SenseVoice보다 정확했습니다(잡음 평균 6.18 → 4.12). 그래서 SNR과 상관없이 항상 Whisper를 씁니다(`scripts/hellcat_dev_route.py`).
- **끝 판정기:** H4의 SNR 적응 규칙에 주최 측 말 끝 분류기 `eot_v1.pt`를 더했습니다(`participants/hellcat_eot_endpointer.py`).
  - 분류기가 "끝났다"(p ≥ 0.98)고 하면 무음 400~800 ms 뒤 끝냅니다. SNR이 낮을수록 짧게 기다립니다.
  - "아직이다"(p ≤ 0.3)고 하면 2.5초를 기다립니다.
  - 그 사이면 텍스트 규칙(1000~800 ms)을 따릅니다.
- **대기 시간을 고른 방법:** 평가셋에서 여러 설정(H6~H15)을 시뮬레이터로 전체 측정해 골랐습니다. 주최 측 S1b~W7b와 같은 방식이고, 시도한 설정과 점수를 PR 문서에 모두 적었습니다.

| 시도 | 내용 | 잡음 평균 CER |
|---|---|---|
| H6 | H4 인식기 + 주최 측 끝 판정기(W7b 설정 그대로) | 10.60 |
| H7~H12 | SNR 적응 + 분류기, 대기 시간 6가지 | 9.43~10.25 |
| H13 | 추정 SNR 12 dB 미만일 때만 Whisper 최종 전사 | 8.67 |
| **H14** | 항상 Whisper 최종 전사 | **8.16** |
| H15 | H14에서 조용할 때 대기 단축 | 8.49 |

### 1. 인식기를 SenseVoiceSmall로 바꿨습니다

SenseVoiceSmall(2024, 2.3억 파라미터)은 인코더와 CTC 출력층만 있어서 한 번의 순전파로 전사가 나옵니다.

- 빠르기 때문에 0.5초마다 **지금까지 들은 음성 전체를 다시 인식**해도 실시간을 넉넉히 따라갑니다.
- 학습 없이 그대로 써도(H2) 주최 측 1위보다 CER이 낮았습니다.
- 끝 판정기가 돌린 인식 결과를 버퍼 길이로 저장해 두고 인식기가 다시 씁니다. 같은 음성을 두 번 계산하지 않습니다.
- 마지막 청크의 결과가 이미 말 끝 무음을 64 ms 이상 들었으면 그 결과를 최종 전사로 씁니다. 그래서 끝 판정 뒤에 계산이 없어 지연이 줄어듭니다.

### 2. 주최 측 학습셋으로 짧게 미세조정했습니다 (H4, H5)

- 데이터: 주최 측 `build_train_set.py`로 만든 학습셋(Zeroth train 샤드 0~2 + FLEURS ko train, 12,597발화 34.1시간, 평가에 안 쓰는 FSD50K 잡음, SNR −3~20 dB, 15 %는 깨끗한 음성)
- 손실: CTC + SenseVoice 태그 분류
- 설정: AdamW lr 5e-5, 워밍업 300 step 뒤 cosine, 배치 오디오 160초, 2 epoch(1,590 step), RTX 5090에서 약 13분
- 체크포인트는 FLEURS **dev**에 잡음을 섞은 CER로만 골랐습니다(잡음 평균 6.87 → 6.19).

### 3. 끝 판정기에 SNR 추정을 더했습니다

주최 측 W6의 VAD 규칙(Silero, 종료 0.8/0.65, 종결 어미면 짧게 대기)을 바탕으로 했습니다.

- 말 시작 전 음성으로 잡음 세기를, Silero 확률 0.8 이상 구간으로 말소리 세기를 재서 SNR을 추정합니다.
- 문장이 끝난 것 같을 때 기다리는 시간을 SNR에 따라 바꿉니다: 5 dB 이하 500 ms, 20 dB 이상 800 ms, 사이는 직선으로 잇습니다. 조용할 때는 VAD가 말 끝을 빨리 잡아서 1초 예산이 남는데, 남는 시간을 문장 사이 쉼에서 더 기다리는 데 씁니다. 그래야 두 문장짜리 발화가 첫 문장에서 잘리지 않습니다.
- 문장이 끝나지 않은 것 같으면 2.5초까지 기다립니다.

### 4. 설정은 기록을 재생해서 골랐습니다

- 발화마다 Silero 확률, 구간별 음성 세기, 청크마다의 인식 결과를 한 번 기록했습니다.
- 그 기록 위에서 끝 판정 규칙만 다시 돌려, 후보 설정마다 시뮬레이터를 다시 돌리지 않고 CER과 지연을 빠르게 계산했습니다(`tools/replay_*.py`).
- 고른 설정을 실제 시뮬레이터로 다시 재서 같은 CER(9.92)이 나오는 것을 확인했습니다.
- 끝 판정 파라미터는 공개 평가셋에서 골랐습니다. 주최 측 시스템(S1b~W6)과 같은 방식이고, PR 문서에 밝혀 두었습니다.

시도했다가 뺀 것: CTC 공백 길이로 끝을 판정하는 규칙(문장 사이 쉼에서 잘려 CER 상승), 재생 속도 5개로 인식해 투표하기(0.3 %p 개선에 비해 계산량이 큼).

## 파일

| 파일 | 내용 |
|---|---|
| `participants/hellcat_sensevoice.py` | 실시간 인식기 (SenseVoiceSmall, 버퍼 재인식, 결과 캐시, 최종 패스 생략) |
| `participants/hellcat_endpointer.py` | SNR 적응 끝 판정기 |
| `participants/hellcat_hybrid.py` | H14 인식기 (SenseVoice 스트림 + Whisper 최종 전사) |
| `participants/hellcat_eot_endpointer.py` | H14 끝 판정기 (SNR 적응 + 주최 측 말 끝 분류기) |
| `participants/H2.json`, `H4.json`, `H5.json`, `H14.json` | 제출 설정 |
| `participants/HELLCAT.md` | PR에 넣은 상세 설명 (설정 선택 과정, 재현 명령) |
| `scripts/hellcat_ft_sensevoice.py` | 미세조정 스크립트 |
| `scripts/hellcat_whisper_ft.sh` | Whisper 미세조정 + CTranslate2 변환 |
| `scripts/hellcat_dev_route.py` | dev에서 SenseVoice와 Whisper 비교 |
| `tools/probe_offline.py`, `probe_multiview.py` | 학습 없는 SenseVoice 성능 점검, 재생 속도 여러 개 투표 실험 |
| `tools/replay_build.py`, `energy_build.py` | 재생용 기록 만들기 |
| `tools/replay_tune.py`, `replay_tune2.py` | 기록을 재생해 끝 판정 설정 탐색 |
| `tools/snr_check.py`, `analyze*.py` | SNR 추정 점검, 오류 분석 |

미세조정 가중치(936 MB): [hellcat_sensevoice_ft_run1.pt](https://github.com/p030610/asr-challenge/releases/download/hellcat-sv-ft-v1/hellcat_sensevoice_ft_run1.pt), sha256 `686f12f640cbc3c593db90c6e12671b408fd2ad467d1f7f0aa1015079f540ccd`. H4·H5·H14 설정이 이 주소에서 자동으로 받습니다.

Whisper 미세조정 가중치(CTranslate2, 1.6 GB): [hellcat-whisper-ft-v1](https://github.com/p030610/asr-challenge/releases/tag/hellcat-whisper-ft-v1), `model.bin` sha256 `ad292599f344572920f07439a80df49fb269a095d71cbc34ba02ed04a0c851c4`. H14 설정이 이 주소에서 자동으로 받습니다.

## 재현

`participants/`와 `scripts/`의 파일을 주최 측 저장소의 같은 위치에 넣고 실행합니다. 명령은 `participants/HELLCAT.md`의 "재현" 절에 있습니다.

## 제출

- PR: [ekgP525/asr-challenge#4](https://github.com/ekgP525/asr-challenge/pull/4)
