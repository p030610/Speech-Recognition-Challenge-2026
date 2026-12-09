"""Check a prediction folder without opening any labels.
Usage: python check_predictions.py <prediction_dir> <data_dir with inputs.jsonl>
Checks: 10 condition files exist, every clip and every public segment has a registered speaker,
and reports how many segments get a different speaker in any two conditions.
"""
import json
import sys
from pathlib import Path

from common import CONDITIONS, read_jsonl


def main():
    folder, data = Path(sys.argv[1]), Path(sys.argv[2])
    inputs = {r['clip_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    table = {}
    for condition in CONDITIONS:
        rows = {r['clip_id']: r for r in read_jsonl(folder/f'{condition}.jsonl')}
        if set(rows) != set(inputs):
            raise SystemExit(f'{condition}: clip IDs differ from inputs.jsonl')
        for cid, row in inputs.items():
            got = {p['segment_id']: p['speaker'] for p in rows[cid]['predictions']}
            want = [s['segment_id'] for s in row['segments']]
            if sorted(got) != sorted(want):
                raise SystemExit(f'{condition}/{cid}: segment IDs differ from inputs.jsonl')
            bad = [s for s, spk in got.items() if spk not in row['registered_speakers']]
            if bad:
                raise SystemExit(f'{condition}/{cid}: speaker not registered for {bad[:3]}')
            for s, spk in got.items():
                table.setdefault((cid, s), []).append(spk)
    changed = sum(len(set(v)) > 1 for v in table.values())
    print(json.dumps({'folder': str(folder), 'conditions': len(CONDITIONS), 'clips': len(inputs), 'segments': len(table),
                      'segments_whose_speaker_changes_across_conditions': changed}))


if __name__ == '__main__':
    main()
