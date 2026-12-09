import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_tune as rt
from evaluation.metrics import levenshtein
from evaluation.normalizer import normalize_nospace as N
from participants.adaptive_silero import FINAL_ENDINGS
man, recs = rt.load(); dec = rt.Decoder()
probe = json.load(open('probe/sv.json', encoding='utf-8'))
P = dict(start=0.5, es=0.8, sil=0.65, ms=500, msi=800, endings=FINAL_ENDINGS)
for c in ['clean', 'snr0']:
    tot = {'cut': [0, 0, 0], 'ok': [0, 0, 0], 'nostart': [0, 0, 0]}
    late = []
    for r in recs:
        m = man[r['id']]
        if m['condition'] != c: continue
        ref = N(m['text']); oracle = levenshtein(ref, N(probe[r['id']]))
        if r['start'] is None:
            k = 'nostart'; e_ = len(ref)
        else:
            gate = max(0, r['start'] - rt.PREROLL); e = rt.endpoint(r, P); end = e if e else r['n']
            txt = dec.cache['%s|%d|%d' % (r['id'], gate, end)][0]
            e_ = levenshtein(ref, N(txt)); k = 'cut' if end / 16000 < m['speech_end'] else 'ok'
            late.append((end / 16000 - m['speech_end'], r['partials'][-1][1][-6:] if r['partials'] else '', r['id']))
        tot[k][0] += 1; tot[k][1] += e_; tot[k][2] += oracle
    refc = sum(len(N(man[r['id']]['text'])) for r in recs if man[r['id']]['condition'] == c)
    print(c, {k: 'n=%d err=%.2f%% oracle=%.2f%%' % (v[0], 100 * v[1] / refc, 100 * v[2] / refc) for k, v in tot.items()})
    late.sort(reverse=True); print('  slowest endpoints:', [(round(a, 2), b) for a, b, _ in late[:8]])
