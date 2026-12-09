"""Hellcat / KBO-Listen: per-pitch events for the TRAIN and DEV clips, rebuilt from the public game records with the
organizers' own procedure (notebooks/03_build_labels.ipynb). Used only to label train/dev utterances.

The 2026 season (the challenge TEST games) is deliberately not downloaded: test answers must come from the audio.
"""
import json, os, sys
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "labels_train_dev.jsonl"
META = sys.argv[2:] or ["train/meta.jsonl"]
REVISION = "6afc8af044e3bba5f326b688e8cb41d7ff7065ec"
BASE = f"https://huggingface.co/datasets/slothman3878/kbo_playbyplay/resolve/{REVISION}/v0"
SEASONS = [2023, 2024, 2025]          # never 2026
STRIKE_CODES = {"T", "S", "V", "W"}

want = set()
for m in META:
    for line in open(m, encoding="utf-8"):
        r = json.loads(line)
        assert r["split"] in ("train", "dev") and r["season"] in SEASONS, r["clip_id"]
        want.add(r["clip_id"])

df = pd.concat([pd.read_parquet(f"{BASE}/kbo_pbp_{y}.parquet").assign(season=y) for y in SEASONS], ignore_index=True)
df = df.rename(columns={"_naver_pitch_name": "pitch_name_ko"})


def apply_pitch(balls, strikes, result):
    if result == "B":
        balls += 1
        return balls, strikes, balls == 4
    if result in STRIKE_CODES:
        strikes += 1
        return balls, strikes, strikes == 3
    if result == "F":
        return balls, min(strikes + 1, 2), False
    if result == "H":
        return balls, strikes, True
    raise ValueError(result)


def num(x):
    return None if pd.isna(x) else int(x)


def build_pa(rows):
    first, last = rows[0], rows[-1]
    who = {"ab": int(first.at_bat_number), "pitcher": first.pitcher_name, "batter": first.batter_name}
    outs = int(first.outs_when_up)
    result = None if pd.isna(last.events) else last.events
    events, tags = [], set()
    if first.pitch_number == 0:
        events.append({"type": "ibb", **who})
        tags.add("ibb")
    else:
        balls, strikes, over = 0, 0, False
        for r in rows:
            if over:
                return [], tags, False
            if (r.balls, r.strikes) == (balls + 1, strikes):
                events.append({"type": "auto_ball", **who, "b": balls + 1, "s": strikes, "o": outs})
                tags.add("pitch_clock")
            elif (r.balls, r.strikes) == (balls, strikes + 1):
                events.append({"type": "auto_strike", **who, "b": balls, "s": strikes + 1, "o": outs})
                tags.add("pitch_clock")
            elif (r.balls, r.strikes) != (balls, strikes):
                return [], tags, False
            balls, strikes, over = apply_pitch(r.balls, r.strikes, r.pitch_result)
            events.append({"type": "pitch", **who, "pitch": int(r.pitch_number), "result": r.pitch_result,
                           "pitch_name": r.pitch_name_ko, "speed": num(r.release_speed_kmh), "b": balls, "s": strikes, "o": outs})
        if result == "hit_by_pitch":
            events[-1]["result"] = "HBP"
            tags.add("hbp")
        elif result == "walk" and not over:
            events.append({"type": "walk_award", **who})
            tags.add("walk_award")
        elif result == "strikeout" and not over:
            events.append({"type": "auto_strike", **who})
            tags.add("pitch_clock")
        elif result is None:
            if last.post_outs != 3:
                return [], tags, False
            events.append({"type": "runner_out", **who})
            tags.add("runner_out")
    events[-1].update({"b": 0, "s": 0, "o": int(last.post_outs), "pa_end": result or "runner_out"})
    return events, tags, True


n = 0
with open(OUT, "w", encoding="utf-8") as f:
    for (game, inning, topbot), half in df.groupby(["game_pk", "inning", "inning_topbot"], sort=False):
        clip_id = f"{game}_{inning:02d}{'T' if topbot == 'top' else 'B'}"
        if clip_id not in want:
            continue
        events, ok, prev_outs = [], True, 0
        for _, pa in half.groupby("at_bat_number", sort=False):
            rows = list(pa.itertuples(index=False))
            if rows[0].outs_when_up != prev_outs:
                ok = False
                break
            pa_events, _, ok = build_pa(rows)
            if not ok:
                break
            events += pa_events
            prev_outs = rows[-1].post_outs
        assert ok, clip_id
        f.write(json.dumps({"clip_id": clip_id, "events": events}, ensure_ascii=False) + "\n")
        n += 1
print("clips with events:", n, "of", len(want), "->", OUT)
