"""Hellcat / KDF v2: the organizers' leave-one-generator-out scoring (v2/scripts/run_logo.py), re-implemented for DEV use.

Rule R1 (their leaderboard rule): threshold = EER point between human/c0 and the SEEN generators' c0 on the threshold
set; a held-out fake is missed when its score is below that threshold.
  mode "dev"  : threshold from half of the dev speakers (seeded), rates on the other half   (their --split dev)
The eval split is never touched here; the final eval scoring runs their own script once.
"""
import numpy as np


def eer(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ths = np.unique(s)
    far = np.array([(s[~y] >= t).mean() for t in ths])
    frr = np.array([(s[y] < t).mean() for t in ths])
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(ths[i])


def r1_dev(rows, S, seen, heldout, seed, cap_q=0.0):
    """rows: dev protocol rows (dicts); S: {utt_id: score}. Returns dict of rates in % for one seed.
    cap_q > 0: scores are capped at that quantile of the threshold half's human/c0 scores before R1 is applied
    (a saturating score: everything above the cap counts as equally 'generated')."""
    spk = sorted({r["speaker"] for r in rows})
    half = set(np.random.default_rng(seed).permutation(spk)[: len(spk) // 2])
    A = [r for r in rows if r["speaker"] in half]
    B = [r for r in rows if r["speaker"] not in half]
    g = lambda rs, s_, rd="c0": np.array([S[r["utt_id"]] for r in rs if r["system"] == s_ and r["rendering"] == rd])
    if cap_q:
        cap = float(np.quantile(g(A, "human"), cap_q))
        S = {u: min(v, cap) for u, v in S.items()}
    hA = g(A, "human")
    gA = np.concatenate([g(A, s_) for s_ in seen])
    tau = eer(np.r_[np.zeros(len(hA)), np.ones(len(gA))], np.r_[hA, gA])[1]
    hB = g(B, "human")
    out = {"tau": tau, "fa_human": 100 * float((hB >= tau).mean())}
    for rd in ("mulaw", "vocos", "bigvgan"):
        v = g(B, "human", rd)
        if len(v):
            out["fa_human_" + rd] = 100 * float((v >= tau).mean())
    for s_ in sorted(set(seen) | set(heldout)):
        v = g(B, s_)
        out["miss_" + s_] = 100 * float((v < tau).mean())
        out["eer_" + s_] = 100 * eer(np.r_[np.zeros(len(hB)), np.ones(len(v))], np.r_[hB, v])[0]
    return out


def summarize(rows, scores_by_fold, gens, seeds=(2026, 2027, 2028)):
    """scores_by_fold: {(fold, seed): {utt_id: score}} with fold in 'all' or 'without_<g>'. Prints the leaderboard view."""
    worst, lines = [], []
    for g_ in gens:
        seen = [x for x in gens if x != g_]
        rs = [r1_dev(rows, scores_by_fold[("without_" + g_, s)], seen, [g_], s) for s in seeds]
        m = np.mean([r["miss_" + g_] for r in rs])
        worst.append(m)
        lines.append("  held out %-13s miss %5.1f [%5.1f,%5.1f]  EER %5.1f  human FA %4.1f  (vocos %4.1f, bigvgan %4.1f, mulaw %4.1f)" % (
            g_, m, min(r["miss_" + g_] for r in rs), max(r["miss_" + g_] for r in rs), np.mean([r["eer_" + g_] for r in rs]),
            np.mean([r["fa_human"] for r in rs]), np.mean([r.get("fa_human_vocos", np.nan) for r in rs]),
            np.mean([r.get("fa_human_bigvgan", np.nan) for r in rs]), np.mean([r.get("fa_human_mulaw", np.nan) for r in rs])))
    print("\n".join(lines))
    print("  => worst miss %.1f | mean miss %.1f   (dev halves, R1, mean of %d seeds)" % (max(worst), np.mean(worst), len(seeds)))
    return max(worst), float(np.mean(worst))
