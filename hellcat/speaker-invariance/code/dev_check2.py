"""Starter-set development only: a harder check built from the Starter set alone.
Each Starter clip gets extra registered speakers who never speak in it: the enrollment audio of
speakers from the other Starter meeting series. More candidates leave more room for errors, so
setting variants can be told apart. Runs the real pipeline.predict().
Usage: python dev_check2.py <starter condition_inputs dir> <labels.jsonl of the STARTER set> [variant-set]
"""
import sys
from pathlib import Path

from common import REPO, read_jsonl
from config import FROZEN, MODELS6
from embedder import Embedder
from pipeline import load_entry, predict

sys.path.insert(0, str(REPO/'speaker_project'))
from hard_tiers import TIERS, tier  # noqa: E402


def augmented(clips):
    out = []
    for clip in clips:
        series = clip['clip_id'][:6]
        enroll = dict(clip['enroll'])
        seen = set()
        for other in clips:
            if other['clip_id'][:6] == series or other['clip_id'][:6] in seen:
                continue
            seen.add(other['clip_id'][:6])
            # one clip per other series, the one with most registered speakers
            best = max((c for c in clips if c['clip_id'][:6] == other['clip_id'][:6]), key=lambda c: len(c['enroll']))
            for spk, refs in best['enroll'].items():
                enroll[f'Z_{best["clip_id"][:7]}_{spk}'] = refs
        out.append(dict(clip, enroll=dict(sorted(enroll.items()))))
    return out


def evaluate(embedder, clips, truth, system, config):
    out = {}
    for clip in clips:
        for p in predict(embedder, clip, system, **config):
            u = truth[clip['clip_id']][p['segment_id']]
            g = 'main' if u['score_eligible'] else tier(u) or 'none'
            for key in (g, 'hard' if g in TIERS else None, 'everything'):
                if key:
                    hit, tot = out.get(key, (0, 0))
                    out[key] = (hit + int(p['speaker'] == u['speaker']), tot + 1)
    return out


def line(name, out):
    print(f'{name:52s}', '  '.join(f'{k[:9]} {out.get(k, (0, 0))[0]:3d}/{out.get(k, (0, 0))[1]:3d}' for k in ('main', 'hard', *TIERS, 'none', 'everything')), flush=True)


def main():
    root, labels = Path(sys.argv[1]), Path(sys.argv[2])
    which = sys.argv[3] if len(sys.argv) > 3 else 'base'
    if 'heldout' in str(labels).replace('\\', '/').split('/'):
        raise SystemExit('Refusing to open held-out labels in a development script.')
    truth = {r['clip_id']: {u['segment_id']: u for u in r['utterances']} for r in read_jsonl(labels)}
    embedder = Embedder(MODELS6)
    clips = [load_entry(root, e) for e in read_jsonl(root/'condition_inputs.jsonl') if e['condition'] == 'pad0000ms_fwd']
    if '--plain' not in sys.argv:
        clips = augmented(clips)
    print('registered speakers per clip:', [len(c['enroll']) for c in clips])
    T, A = FROZEN['timing'], FROZEN['acoustic']
    variants = {}
    if which == 'base':
        variants['acoustic frozen'] = ('acoustic', A)
        variants['acoustic no-refine'] = ('acoustic', dict(A, refine=False))
        variants['timing frozen'] = ('timing', T)
        variants['timing no-refine'] = ('timing', dict(T, refine=False))
        variants['timing overlap-only'] = ('timing', dict(T, w_abut=0.))
        variants['timing abut-only'] = ('timing', dict(T, w_overlap=0.))
        for w in (.05, .1, .3, .5, 1.):
            variants[f'timing abut{w}'] = ('timing', dict(T, w_abut=w))
        for w in (.2, .3, .5, 10.):
            variants[f'timing overlap{w}'] = ('timing', dict(T, w_overlap=w))
        for margin, min_dur, lam in ((.05, 1., 1.), (.2, 1., 1.), (.1, .5, 1.), (.1, 2., 1.), (.1, 1., .5), (.1, 1., 2.), (.1, 1., 4.)):
            variants[f'timing refine margin{margin} mindur{min_dur} lam{lam}'] = ('timing', dict(T, margin=margin, min_dur=min_dur, lam=lam))
        for m in MODELS6:
            variants[f'timing without {m}'] = ('timing', dict(T, models=[x for x in MODELS6 if x != m]))
        for m in MODELS6:
            variants[f'timing only {m}'] = ('timing', dict(T, models=[m]))
    else:
        import dev_variants
        variants = dev_variants.VARIANTS[which](T, A)
    for name, (system, config) in variants.items():
        line(name, evaluate(embedder, clips, truth, system, config))
    embedder.save()


if __name__ == '__main__':
    main()
