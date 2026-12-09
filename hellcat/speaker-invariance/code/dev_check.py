"""Starter-set development only: run the real pipeline.predict() with setting variants and tally by tier.
Usage: python dev_check.py <starter condition_inputs dir> <labels.jsonl of the STARTER set>
"""
import sys
from pathlib import Path

from common import REPO, read_jsonl
from config import FROZEN, MODELS6
from embedder import Embedder
from pipeline import load_entry, predict

sys.path.insert(0, str(REPO/'speaker_project'))
from hard_tiers import TIERS, tier  # noqa: E402


def main():
    root, labels = Path(sys.argv[1]), Path(sys.argv[2])
    if 'heldout' in str(labels).replace('\\', '/').split('/'):
        raise SystemExit('Refusing to open held-out labels in a development script.')
    truth = {r['clip_id']: {u['segment_id']: u for u in r['utterances']} for r in read_jsonl(labels)}
    embedder = Embedder(MODELS6)
    clips = [load_entry(root, e) for e in read_jsonl(root/'condition_inputs.jsonl') if e['condition'] == 'pad0000ms_fwd']
    variants = {'acoustic frozen': ('acoustic', FROZEN['acoustic']),
                'acoustic no-refine': ('acoustic', dict(FROZEN['acoustic'], refine=False)),
                'timing frozen': ('timing', FROZEN['timing']),
                'timing no-refine': ('timing', dict(FROZEN['timing'], refine=False)),
                'timing overlap-only (abut 0)': ('timing', dict(FROZEN['timing'], w_abut=0.)),
                'timing abut-only (overlap 0)': ('timing', dict(FROZEN['timing'], w_overlap=0.))}
    for w_abut in (.1, .3, .5):
        variants[f'timing abut{w_abut}'] = ('timing', dict(FROZEN['timing'], w_abut=w_abut))
    for w_overlap in (.3, .5, 10.):
        variants[f'timing overlap{w_overlap}'] = ('timing', dict(FROZEN['timing'], w_overlap=w_overlap))
    for margin, min_dur, lam in ((.05, 1., 1.), (.2, 1., 1.), (.1, 2., 1.), (.1, 1., .5), (.1, 1., 2.)):
        variants[f'timing refine margin{margin} mindur{min_dur} lam{lam}'] = ('timing', dict(FROZEN['timing'], margin=margin, min_dur=min_dur, lam=lam))
    for name, (system, config) in variants.items():
        out = {}
        for clip in clips:
            for p in predict(embedder, clip, system, **config):
                u = truth[clip['clip_id']][p['segment_id']]
                g = 'main' if u['score_eligible'] else tier(u) or 'none'
                for key in (g, 'hard' if g in TIERS else None, 'everything'):
                    if key:
                        hit, tot = out.get(key, (0, 0))
                        out[key] = (hit + int(p['speaker'] == u['speaker']), tot + 1)
        print(f'{name:48s}', '  '.join(f'{k[:9]} {out.get(k, (0, 0))[0]:3d}/{out.get(k, (0, 0))[1]:3d}' for k in ('main', 'hard', *TIERS, 'none', 'everything')), flush=True)
    embedder.save()


if __name__ == '__main__':
    main()
