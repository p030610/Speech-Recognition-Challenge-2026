# Hellcat — KDF (Korean Deepfake-voice Detection Challenge)

17조 챌린지 [KDF](https://github.com/JunYoungHur/kdf-challenge) Eval 1,371개에 대한 Hellcat 팀 결과입니다.

| System | EER unseen ↓ | EER seen ↓ | EER all ↓ | vocos ↓ | bigvgan ↓ |
|---|---|---|---|---|---|
| Hellcat | 4.60 | 0.00 | 3.45 | 0.00 | 4.60 |

값은 %이며 주최 측 `evaluation/evaluate.py`로 채점했습니다.

- 점수 파일 (`utt_id,score`, 높을수록 가짜): `scores_hellcat.csv`
- 채점 결과: `score_hellcat.json`
- 코드: `code/`

## 규칙 관련 고지

- BigVGAN으로 만든 음성과 BigVGAN 모델은 학습·검증에 쓰지 않았습니다.
- Eval 파일은 학습에 쓰지 않았습니다. 추론은 음성만 입력으로 받으며 파일 이름과 `protocol.csv`의 정답 열은 쓰지 않습니다.
- 사용한 외부 공개 자원
  - 사전학습 모델: microsoft/wavlm-large, facebook/wav2vec2-xls-r-300m
  - 재합성에 쓴 공개 모델: charactr/vocos-encodec-24khz, microsoft/speecht5_hifigan, speechbrain/tts-hifigan-libritts-16kHz, speechbrain/tts-hifigan-libritts-22050Hz, speechbrain/tts-hifigan-ljspeech, facebook/encodec_24khz, descript/dac_16khz, descript/dac_24khz, descript/dac_44khz, kyutai/mimi, hubertsiuzdak/snac_24khz, dg845/univnet-dev, torchaudio Griffin-Lim
  - 추가 음성: Zeroth-Korean train 분할 중 KDF train 화자의 문장, LibriSpeech (dev-clean, dev-other, test-other), FLEURS ko_kr train. Zeroth-Korean test와 KDF dev 화자의 음성은 쓰지 않았습니다.
- 개발 중 Eval을 네 번 채점했습니다 (EER unseen 20.79 → 19.69 → 18.60 → 4.60). 각 버전의 구성은 채점 전에 고정했습니다.

음성과 기준 프로토콜은 주최 측 `kdf_eval_v1`(원천: Zeroth-Korean, CC BY 4.0)이며, 이 폴더는 주최 측 음성을 다시 배포하지 않습니다.
