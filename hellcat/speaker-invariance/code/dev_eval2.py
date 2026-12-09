"""Starter-set development only (second round): joint-decoding variants.
Usage: python dev_eval2.py <dev_scores.pkl> <labels.jsonl of the STARTER set>
"""
import sys

import numpy as np

from dev_eval import fused, load, refined_scores, show, tally
from pipeline import decode

MODELS6 = ['resnet34', 'resnet152', 'resnet221', 'resnet293', 'ecapa1024', 'dfresnet114']


def mrf(clip, unary, w_abut=.2, w_overlap=10., w_gap=0., gap_max=.5):
    spans = [(t['start'], t['end']) for t in clip['targets']]
    order = sorted(range(len(spans)), key=lambda i: spans[i])
    pos = {i: p for p, i in enumerate(order)}
    overlap = [(pos[i], pos[j]) for i, j in clip['overlap']]
    abut = [(pos[i], pos[j]) for i, j in clip['abut']]
    extra = []
    if w_gap:
        for a in range(len(order)-1):
            gap = spans[order[a+1]][0] - spans[order[a]][1]
            if 1e-4 < gap < gap_max:
                extra.append((a, a+1))
    # decode() takes one penalty weight for "overlap" edges; fold the gap prior in by scaling a copy.
    if extra:
        assignment = decode_multi(unary[order], [(overlap, -w_overlap), (abut, w_abut), (extra, -w_gap)])
    else:
        assignment = decode(unary[order], overlap, abut, w_abut, w_overlap)
    return np.array([assignment[pos[i]] for i in range(len(spans))])


def decode_multi(unary, edge_sets):
    """Same as decode() but with several weighted edge sets (same-speaker bonus if weight>0, penalty if <0)."""
    n = len(unary)
    big = []
    for edges, weight in edge_sets:
        big += [(min(i, j), max(i, j), weight) for i, j in edges]
    table = {}
    for i, j, w in big:
        table[(i, j)] = table.get((i, j), 0.) + w
    pos_edges = [(i, j) for (i, j), w in table.items() if w > 0]
    neg_edges = [(i, j) for (i, j), w in table.items() if w < 0]
    # Reuse decode by passing unit weights through a tiny wrapper: build explicit edge dict.
    from pipeline import decode as _d  # noqa: F401
    return _decode_table(unary, table)


def _decode_table(unary, edges):
    n, k = unary.shape
    last = list(range(n))
    for (i, j) in edges:
        last[i] = max(last[i], j)
    states, frontier = {(): (0., ())}, []
    for t in range(n):
        nxt = {}
        keep = [idx for idx, node in enumerate(frontier) if last[node] > t]
        for key, (score, path) in states.items():
            for s in range(k):
                value = score + unary[t, s]
                for idx, node in enumerate(frontier):
                    w = edges.get((node, t))
                    if w is not None and key[idx] == s:
                        value += w
                new_key = tuple(key[idx] for idx in keep) + ((s,) if last[t] > t else ())
                if new_key not in nxt or value > nxt[new_key][0]:
                    nxt[new_key] = (value, path + (s,))
        frontier = [frontier[idx] for idx in keep] + ([t] if last[t] > t else [])
        states = nxt
    return list(max(states.values(), key=lambda v: v[0])[1])


def main():
    data = load(sys.argv[1], sys.argv[2])
    M = MODELS6
    print('--- acoustic, 6 models (campplus dropped)')
    for v in ('full', 'full_tile2', 'pad15', 'excl0.5'):
        show(f'6 {v} argmax', tally(data, lambda c: fused(c, v, M).argmax(1)))
    show('6 full+tile2 argmax', tally(data, lambda c: (fused(c, 'full', M)+fused(c, 'full_tile2', M)).argmax(1)))
    show('6 full+tile2+pad15 argmax', tally(data, lambda c: (fused(c, 'full', M)+fused(c, 'full_tile2', M)+fused(c, 'pad15', M)).argmax(1)))
    print('--- acoustic + prototype refinement (6 models, full)')
    for margin in (.05, .1, .2):
        for min_dur in (1., 2.):
            for lam in (.5, 1., 2.):
                def chooser(c):
                    base = fused(c, 'full', M)
                    return refined_scores(c, M, base.argmax(1), base, 'full', ('full',), margin, min_dur, lam)['full'].argmax(1)
                show(f'refine margin{margin} mindur{min_dur} lam{lam}', tally(data, chooser))
    print('--- joint decoding, 6 models')
    for v in ('full', 'full_tile2', 'pad15'):
        for w_overlap in (.1, .2, .3, .5, 1., 10.):
            for w_abut in (0., .1, .2, .3, .5):
                show(f'{v} overlap{w_overlap} abut{w_abut}', tally(data, lambda c: mrf(c, fused(c, v, M), w_abut, w_overlap)))
    print('--- + short-gap prior')
    for w_gap in (.05, .1, .2, .5):
        show(f'full overlap10 abut0.2 gap{w_gap}', tally(data, lambda c: mrf(c, fused(c, 'full', M), .2, 10., w_gap)))
    print('--- joint decoding after prototype refinement (decode -> refine -> decode)')
    for margin in (.1, .2):
        for lam in (.5, 1.):
            def chooser(c):
                base = fused(c, 'full', M)
                first = mrf(c, base, .2, 10.)
                return mrf(c, refined_scores(c, M, first, base, 'full', ('full',), margin, 1., lam)['full'], .2, 10.)
            show(f'mrf-refine-mrf margin{margin} lam{lam}', tally(data, chooser))
    print('--- single models with joint decoding (overlap10 abut0.2)')
    for m in M + ['campplus']:
        show(f'{m} full mrf', tally(data, lambda c: mrf(c, fused(c, 'full', [m]), .2, 10.)))
    print('--- per-clip errors for the candidate (6 full, overlap10 abut0.2)')
    for cid, c in data.items():
        choice = mrf(c, fused(c, 'full', M), .2, 10.)
        wrong = [(c['targets'][i]['segment_id'][-3:], c['tier'][i], round(c['targets'][i]['end']-c['targets'][i]['start'], 2)) for i in range(len(choice)) if choice[i] != c['truth'][i]]
        print(cid, len(c['speakers']), 'spk', 'errors', wrong)
    print('--- zero-gap pairs with different true speakers')
    for cid, c in data.items():
        for i, j in c['abut']:
            if c['truth'][i] != c['truth'][j]:
                base = fused(c, 'full', M)
                print(cid, c['targets'][i], c['targets'][j], c['tier'][i], c['tier'][j], np.round(base[i], 2), np.round(base[j], 2), 'truth', c['truth'][i], c['truth'][j])


if __name__ == '__main__':
    main()
