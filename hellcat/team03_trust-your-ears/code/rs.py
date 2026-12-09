"""Confusion-set rescoring on top of ROVER.

ROVER (hc.rover) picks the majority string at every aligned position. Here the losing strings are kept as
single-edit alternatives of the fused transcript, so that a second stage can decide per edit, with
audio-conditioned and language-model scores, whether the alternative is better.
"""
import re
import hc


def slots(hyps, weights):
    """ROVER alignment. Returns (raw pivot, P, slot votes, gap votes, total weight, slot voters, gap voters)."""
    p = hc.mbr(hyps, weights)
    raw = hyps[p]
    P = raw.replace(" ", "")
    slot = [dict() for _ in P]
    gap = [dict() for _ in range(len(P) + 1)]
    sv = [dict() for _ in P]
    gv = [dict() for _ in range(len(P) + 1)]

    def vote(d, v, i, s, w, k):
        d[i][s] = d[i].get(s, 0) + w
        v[i].setdefault(s, []).append(k)

    for k, h in enumerate(hyps):
        H = h.replace(" ", "")
        w = weights[k]
        if k == p:
            for i, ch in enumerate(P):
                vote(slot, sv, i, ch, w, k)
            continue
        for tag, i1, i2, j1, j2 in hc._opcodes(P, H):
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for d in range(i2 - i1):
                    vote(slot, sv, i1 + d, H[j1 + d], w, k)
            elif tag == "insert":
                vote(gap, gv, i1, H[j1:j2], w, k)
            else:
                vote(slot, sv, i1, H[j1:j2], w, k)
                for i in range(i1 + 1, i2):
                    vote(slot, sv, i, "", w, k)
    return raw, P, slot, gap, sum(weights), sv, gv


def build(raw, P, sc, gc):
    """sc[i]: chosen string for slot i, gc[i]: chosen insertion before slot i (len(P)+1 entries)."""
    res, idx = [], 0
    for ch in raw:
        if ch == " ":
            res.append(" ")
        else:
            res.append(gc[idx] + sc[idx])
            idx += 1
    return re.sub(r"\s+", " ", "".join(res) + gc[len(P)]).strip()


def base_choice(P, slot, gap, tot):
    sc = [max(slot[i].items(), key=lambda kv: (kv[1], kv[0] == P[i]))[0] for i in range(len(P))]
    gc = []
    for g in gap:
        if not g:
            gc.append("")
            continue
        s, v = max(g.items(), key=lambda kv: kv[1])
        gc.append(s if v > tot / 2 else "")
    return sc, gc


def alternatives(hyps, weights, min_share=0.08, max_alts=40):
    """Returns (base text, list of alternatives). Each alternative is a dict:
    text, kind ('slot'|'gap'), pos, alt, base (the string it replaces), share_alt, share_base, voters (system indexes)."""
    raw, P, slot, gap, tot, sv, gv = slots(hyps, weights)
    if not P:
        return raw, []
    sc, gc = base_choice(P, slot, gap, tot)
    base = build(raw, P, sc, gc)
    alts = []
    for i in range(len(P)):
        for s, v in slot[i].items():
            if s != sc[i] and v / tot >= min_share:
                alts.append(dict(text=build(raw, P, sc[:i] + [s] + sc[i + 1:], gc), kind="slot", pos=i, alt=s, base=sc[i],
                                 share_alt=v / tot, share_base=slot[i][sc[i]] / tot, voters=sv[i][s]))
    for i in range(len(P) + 1):
        none_share = 1 - sum(gap[i].values()) / tot
        cur_share = gap[i][gc[i]] / tot if gc[i] else none_share
        for s, v in gap[i].items():
            if s != gc[i] and v / tot >= min_share:
                alts.append(dict(text=build(raw, P, sc, gc[:i] + [s] + gc[i + 1:]), kind="gap", pos=i, alt=s, base=gc[i],
                                 share_alt=v / tot, share_base=cur_share, voters=gv[i][s]))
        if gc[i] and none_share >= min_share:
            alts.append(dict(text=build(raw, P, sc, gc[:i] + [""] + gc[i + 1:]), kind="gap", pos=i, alt="", base=gc[i],
                             share_alt=none_share, share_base=cur_share, voters=[]))
    alts = [a for a in alts if a["text"] != base]
    alts.sort(key=lambda a: -a["share_alt"])
    return base, alts[:max_alts]


def apply_edits(hyps, weights, edits):
    """edits: list of (kind, pos, alt). At most one edit per (kind, pos) is applied (the first given)."""
    raw, P, slot, gap, tot, _, _ = slots(hyps, weights)
    if not P:
        return raw
    sc, gc = base_choice(P, slot, gap, tot)
    seen = set()
    for kind, pos, alt in edits:
        if (kind, pos) in seen:
            continue
        seen.add((kind, pos))
        if kind == "slot":
            sc[pos] = alt
        else:
            gc[pos] = alt
    return build(raw, P, sc, gc)


# ---------------------------------------------------------------- region edits relative to the fused transcript
def _nonequal(B, H):
    return [(i1, i2, H[j1:j2]) for tag, i1, i2, j1, j2 in hc._opcodes(B, H) if tag != "equal"]


def _overlaps(op, i1, i2):
    a1, a2 = op[0], op[1]
    if i1 == i2:  # insertion point
        return a1 <= i1 <= a2
    if a1 == a2:
        return i1 <= a1 <= i2
    return a1 < i2 and a2 > i1


def apply_regions(base, edits):
    """edits: iterable of (i1, i2, s) on the space-free base; overlapping edits are skipped (first wins)."""
    chars, pre, buf = [], [], ""
    for ch in base:
        if ch == " ":
            buf += " "
        else:
            chars.append(ch)
            pre.append(buf)
            buf = ""
    taken, by_start = [], {}
    for i1, i2, s in edits:
        if any(_overlaps((a1, a2), i1, i2) for a1, a2, _ in taken):
            continue
        taken.append((i1, i2, s))
        by_start[i1] = (i2, s)
    out, i = [], 0
    while i <= len(chars):
        sp = pre[i] if i < len(chars) else buf
        if i in by_start:
            i2, s = by_start[i]
            out.append(sp + s)
            if i2 > i:
                i = i2
                continue
            if i < len(chars):
                out.append(chars[i])
            i += 1
            continue
        if i < len(chars):
            out.append(sp + chars[i])
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def region_alternatives(hyps, weights, min_share=0.08, max_alts=40, max_len=3):
    """Single-edit alternatives of the ROVER transcript, where an edit is a whole differing region
    (possibly several characters) proposed by one or more systems.
    Returns (base, [dict(text, i1, i2, alt, old, share_alt, share_keep, voters)])."""
    base = hc.rover(hyps, weights)
    B = base.replace(" ", "")
    tot = sum(weights)
    ops = [_nonequal(B, h.replace(" ", "")) for h in hyps]
    props = {}
    for k, lst in enumerate(ops):
        for key in lst:
            e = props.setdefault(key, [0.0, []])
            e[0] += weights[k]
            e[1].append(k)
    alts = []
    for (i1, i2, s), (w, vs) in props.items():
        if w / tot < min_share or max(len(s), i2 - i1) > max_len:  # long edits are hallucinations or cut audio (Train)
            continue
        keep = sum(weights[k] for k, lst in enumerate(ops) if not any(_overlaps(op, i1, i2) for op in lst))
        text = apply_regions(base, [(i1, i2, s)])
        if hc.normalize(text) == hc.normalize(base):
            continue
        alts.append(dict(text=text, i1=i1, i2=i2, alt=s, old=B[i1:i2], share_alt=w / tot, share_keep=keep / tot, voters=vs))
    alts.sort(key=lambda a: -a["share_alt"])
    return base, alts[:max_alts]
