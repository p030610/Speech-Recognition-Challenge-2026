"""Run the frozen pipeline on every input condition and write one <condition>.jsonl per condition.

Usage: python run_conditions.py <condition_inputs_dir> <output_dir> [--system timing|acoustic]
The input directory is the output of the organizer's
  python speaker_project/make_condition_inputs.py --data <set> --output <condition_inputs_dir>
Each condition is processed from its own WAV (enrollment + conversation with the stated leading silence
and enrollment order). No labels or transcripts are read.
"""
import argparse
import json
import time
from pathlib import Path

from common import CONDITIONS, MODEL_DIR, read_jsonl, sha256
from config import FROZEN
from embedder import Embedder
from pipeline import load_entry, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--system', default='timing', choices=('timing', 'acoustic'))
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    config = FROZEN[args.system]
    embedder = Embedder(config['models'], args.threads)
    size = lambda: sum(len(embedder.cache[m]) for m in config['models'])
    before, computed = size(), {}
    entries = read_jsonl(args.inputs/'condition_inputs.jsonl')
    args.output.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        rows = []
        for entry in entries:
            if entry['condition'] != condition:
                continue
            if sha256(args.inputs/entry['audio']) != entry['input_wav_sha256']:
                raise ValueError(f'Input WAV checksum mismatch: {entry["audio"]}')
            clip = load_entry(args.inputs, entry)
            rows.append({'clip_id': clip['clip_id'], 'predictions': predict(embedder, clip=clip, system=args.system, **config)})
        (args.output/f'{condition}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        embedder.save()
        computed[condition], before = size() - before, size()
        print(condition, len(rows), 'clips', 'new embeddings', computed[condition], f'{time.perf_counter()-started:.0f}s', flush=True)
    manifest = json.loads((MODEL_DIR/'manifest.json').read_text())
    report = {'system': args.system, 'config': config, 'conditions': CONDITIONS,
              'models': {m: manifest[m] for m in config['models']},
              'new_embeddings_computed_per_condition': computed,
              'labels_or_transcripts_read': False, 'elapsed_seconds': time.perf_counter() - started}
    (args.output/'run_manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
