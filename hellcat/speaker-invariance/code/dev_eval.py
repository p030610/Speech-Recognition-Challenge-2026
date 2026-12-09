"""Starter-set development only: join saved score matrices with the Starter labels and compare variants.
Usage: python dev_eval.py <dev_scores.pkl> <labels.jsonl of the STARTER set>
This is the only script here that opens labels; it must never be pointed at the held-out labels.
"""
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np

from common import MODELS, REPO, read_jsonl
from pipeline import decode

sys.path.insert(0, str(REPO/'speaker_project'))
from hard_tiers import TIERS, tier  # noqa: E402


def load(score_path, label_path):
    if 'heldout' in str(label_path).replace('\\', '/').split('/'):
        raise SystemExit('Refusing to open held-out labels in a development script.')
    data = pickle.loads(Path(score_path).read_bytes())
    for row in read_jsonl(label_path):
        clip = data[row['clip_id']]
        by_id = {u['segment_id']: u for u in row['utterances']}
        clip['truth'] = [clip['speakers'].index(by_id[t['segment_id']]['speaker']) for t in clip['targets']]
        clip['tier'] = [('main' if by_id[t['segment_id']]['score_eligible'] else tier(by_id[t['segment_id']]) or 'none') for t in clip['targets']]
        clip['split'] = row['split']
    return data


def fused(clip, variant, models, weights=None):
    return sum((1. if weights is None else weights[m])*clip['scores'][variant][m] for m in models)/(len(models) if weights is None else sum(weights[m] for m in models))


def tally(data, chooser):
    """chooser(clip) -> array of speaker indices. Returns counts per tier."""
    out = {}
    for clip in data.values():
        choice = chooser(clip)
        for c, t, g in zip(choice, clip['truth'], clip['tier']):
            for key in (g, 'hard' if g in TIERS else None, 'everything'):
                if key:
                    hit, tot = out.get(key, (0, 0))
                    out[key] = (hit + int(c == t), tot + 1)
    return out


def show(name, counts):
    cols = ('main', 'hard', *TIERS, 'none', 'everything')
    print(f'{name:58s}', '  '.join(f'{k[:9]} {counts.get(k, (0, 0))[0]:3d}/{counts.get(k, (0, 0))[1]:3d}' for k in cols))


def timing_choice(clip, seg, turn, w_seg=1., w_turn=1.):
    n = len(clip['targets'])
    groups = clip['groups']
    spans = [(t['start'], t['end']) for t in clip['targets']]
    unary = w_seg*seg + w_turn*turn
    order = sorted(range(len(groups)), key=lambda g: (min(spans[i][0] for i in groups[g]), max(spans[i][1] for i in groups[g])))
    index = {i: pos for pos, g in enumerate(order) for i in groups[g]}
    group_unary = np.stack([unary[groups[g]].mean(axis=0) for g in order])
    group_overlap = sorted({(min(index[i], index[j]), max(index[i], index[j])) for i, j in clip['overlap'] if index[i] != index[j]})
    assignment = decode(group_unary, group_overlap)
    return np.array([assignment[index[i]] for i in range(n)])


def mrf_choice(clip, seg, w_abut=.3, w_overlap=10., turn=None, w_turn=0.):
    """Soft version: one node per segment, bonus for the same speaker on zero-gap pairs, penalty on overlapping pairs."""
    spans = [(t['start'], t['end']) for t in clip['targets']]
    order = sorted(range(len(spans)), key=lambda i: spans[i])
    pos = {i: p for p, i in enumerate(order)}
    unary = seg if turn is None else seg + w_turn*turn
    assignment = decode(unary[order], [(pos[i], pos[j]) for i, j in clip['overlap']], [(pos[i], pos[j]) for i, j in clip['abut']], w_abut, w_overlap)
    return np.array([assignment[pos[i]] for i in range(len(spans))])


def unit_rows(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def refined_scores(clip, models, choice, base, variant_vec='excl0.5', variants_out=('full', 'excl0.5', 'turn0.5'), margin=.1, min_dur=1., lam=1.):
    """Add confidently assigned conversation segments to the speaker prototypes and rescore (no labels)."""
    spans = [(t['start'], t['end']) for t in clip['targets']]
    top2 = np.sort(base, axis=1)[:, -2:]
    conf = [i for i in range(len(spans)) if spans[i][1]-spans[i][0] >= min_dur and top2[i, 1]-top2[i, 0] >= margin]
    out = {v: 0. for v in variants_out}
    for m in models:
        proto = []
        for k, refs in enumerate(clip['refs'][m]):
            total = refs.sum(axis=0)
            for i in conf:
                if choice[i] == k:
                    total = total + lam*min(spans[i][1]-spans[i][0], 3.)/3.*clip['vectors'][variant_vec][m][i]
            proto.append(total/np.linalg.norm(total))
        proto = np.stack(proto)
        for v in variants_out:
            out[v] = out[v] + clip['vectors'][v][m] @ proto.T/len(models)
    return out


def main():
    data = load(sys.argv[1], sys.argv[2])
    models = list(MODELS)
    print('--- single models, acoustic (own audio only)')
    for m in models:
        show(f'{m} full', tally(data, lambda c: fused(c, 'full', [m]).argmax(1)))
    for m in models:
        show(f'{m} full_tile2', tally(data, lambda c: fused(c, 'full_tile2', [m]).argmax(1)))
    for m in models:
        show(f'{m} pad15', tally(data, lambda c: fused(c, 'pad15', [m]).argmax(1)))
    print('--- ensembles, acoustic')
    for variant in ('full', 'full_tile2', 'pad15'):
        show(f'all7 {variant}', tally(data, lambda c: fused(c, variant, models).argmax(1)))
    for r in (2, 3, 4):
        best = sorted(((tally(data, lambda c: fused(c, 'full', list(combo)).argmax(1)), combo) for combo in itertools.combinations(models, r)),
                      key=lambda x: -(x[0]['hard'][0] + x[0]['main'][0]))[:4]
        for counts, combo in best:
            show('+'.join(combo), counts)
    print('--- timing structure (all7)')
    for min_excl in (.3, .5, .8):
        show(f'excl{min_excl} argmax (no decode)', tally(data, lambda c: fused(c, f'excl{min_excl}', models).argmax(1)))
        show(f'turn{min_excl} argmax (no decode)', tally(data, lambda c: fused(c, f'turn{min_excl}', models).argmax(1)))
        for w_seg, w_turn in ((1, 0), (0, 1), (1, 1), (1, 2)):
            show(f'excl{min_excl} seg{w_seg} turn{w_turn} + overlap decode',
                 tally(data, lambda c: timing_choice(c, fused(c, f'excl{min_excl}', models), fused(c, f'turn{min_excl}', models), w_seg, w_turn)))
    print('--- soft MRF (all7)')
    for variant in ('full', 'excl0.3', 'excl0.5', 'excl0.8'):
        for w_abut in (0., .05, .1, .2, .3, .5, 1., 3.):
            show(f'{variant} mrf abut{w_abut}', tally(data, lambda c: mrf_choice(c, fused(c, variant, models), w_abut)))
    show('full mrf abut0.3 no-overlap-constraint', tally(data, lambda c: mrf_choice(c, fused(c, 'full', models), .3, 0.)))
    show('turnraw argmax', tally(data, lambda c: fused(c, 'turnraw', models).argmax(1)))
    show('full seg1 turnraw1 + overlap decode', tally(data, lambda c: timing_choice(c, fused(c, 'full', models), fused(c, 'turnraw', models))))


if __name__ == '__main__':
    main()
