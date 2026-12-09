"""Starter-set development only: compute per-model score matrices for several crop variants and save them.
Usage: python dev_scores.py <condition_inputs_dir> <out.pkl> [condition]
Reads no labels. (dev_eval.py joins these with the Starter labels.)
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from common import MODELS, read_jsonl
from embedder import Embedder
from pipeline import crop, load_entry, scores_for, structure, subtract


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    condition = sys.argv[3] if len(sys.argv) > 3 else 'pad0000ms_fwd'
    models = list(MODELS)
    embedder = Embedder(models)
    result = {}
    for entry in read_jsonl(root/'condition_inputs.jsonl'):
        if entry['condition'] != condition:
            continue
        started = time.perf_counter()
        clip = load_entry(root, entry)
        targets = clip['targets']
        n = len(targets)
        spans = [(t['start'], t['end']) for t in targets]
        tmin, tmax = min(s for s, _ in spans), max(e for _, e in spans)
        groups, abut, overlap = structure(targets)
        variants = {'full': [[s] for s in spans],
                    'pad15': [[(max(tmin, s-.15), min(tmax, e+.15))] for s, e in spans]}
        for min_excl in (.3, .5, .8):
            pieces = []
            for i in range(n):
                clean = subtract(spans[i], [spans[j] for j in range(n) if j != i])
                pieces.append(clean if sum(e-s for s, e in clean) >= min_excl else [spans[i]])
            variants[f'excl{min_excl}'] = pieces
            turn = [None]*n
            for group in groups:
                members = set(group)
                own = sorted(spans[i] for i in group)
                clean = [p for sp in own for p in subtract(sp, [spans[j] for j in range(n) if j not in members])]
                use = clean if sum(e-s for s, e in clean) >= min_excl else own
                for i in group:
                    turn[i] = use
            variants[f'turn{min_excl}'] = turn
        turn_raw = [None]*n
        for group in groups:
            for i in group:
                turn_raw[i] = sorted(spans[i] for i in group)
        variants['turnraw'] = turn_raw
        scores = {v: {m: scores_for(embedder, [m], clip, pieces) for m in models} for v, pieces in variants.items()}
        scores['full_tile2'] = {m: scores_for(embedder, [m], clip, variants['full'], min_seconds=2.) for m in models}
        vectors = {v: {m: np.stack([embedder.embed(m, crop(clip['audio'], p)) for p in variants[v]]) for m in models}
                   for v in ('full', 'excl0.5', 'turn0.5')}
        refs = {m: [np.stack([embedder.embed(m, r) for r in rs]) for rs in clip['enroll'].values()] for m in models}
        result[clip['clip_id']] = {'speakers': list(clip['enroll']), 'targets': targets, 'groups': groups, 'abut': abut,
                                   'overlap': overlap, 'scores': scores, 'vectors': vectors, 'refs': refs, 'pieces': variants}
        embedder.save()
        print(clip['clip_id'], n, f'{time.perf_counter()-started:.1f}s', flush=True)
    out.write_bytes(pickle.dumps(result))


if __name__ == '__main__':
    main()
