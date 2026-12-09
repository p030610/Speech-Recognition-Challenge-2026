import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_tune as rt
from participants.adaptive_silero import FINAL_ENDINGS
from participants.hellcat_sensevoice import clean_text
man, recs = rt.load(); dec = rt.Decoder()
P = dict(start=0.5, es=0.8, sil=0.65, ms=400, msi=2500, endings=FINAL_ENDINGS)
cond = sys.argv[1] if len(sys.argv) > 1 else 'clean'
n = 0
for r in recs:
    m = man[r['id']]
    if m['condition'] != cond or r['start'] is None: continue
    e = rt.endpoint(r, P); end = (e or r['n']) / 16000
    if end < m['speech_end']:
        gate = max(0, r['start'] - rt.PREROLL)
        c = (int(end * 16000) - 1) // rt.CHUNK
        part = clean_text({b: t for b, t, _ in r['partials']}.get(c * rt.CHUNK, ''))
        fin = clean_text(dec.cache['%s|%d|%d' % (r['id'], gate, e or r['n'])][0])
        print('%s cut %.2fs before end (dur %.1f) | partial: ...%s | ref: %s' % (r['id'], m['speech_end'] - end, m['speech_end'] - m['speech_start'], part[-25:], m['text'][:70]))
        n += 1
print(n)
