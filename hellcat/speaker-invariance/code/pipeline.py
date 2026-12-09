"""Registered-speaker attribution for one input condition. Reads audio, enrollment intervals and
target segment times only (condition_inputs.jsonl from the organizer's make_condition_inputs.py).
Never reads labels or transcripts.

Two systems share the same embeddings:
  acoustic : each segment is scored on its own audio against the speaker prototypes (model ensemble);
             the prototypes are then extended once with long, confidently assigned segments of the
             same conversation and the segments are rescored. Segment times of other segments are not used.
  timing   : the same scores, plus two facts read from the given target times and decoded jointly:
             (a) targets that overlap in time are different speakers (penalty for the same speaker),
             (b) a target that starts exactly where another ends usually continues the same turn (bonus).
All steps depend only on time differences and on speaker IDs in sorted order, so leading silence and
enrollment order cannot change the result.
"""
import hashlib
import wave

import numpy as np

RATE = 16000
ABUT_TOL = 1e-4        # seconds; "starts exactly where another ends"
OVERLAP_MIN = .05      # seconds; shorter overlaps are treated as touching


def read_wav(path):
    with wave.open(str(path), 'rb') as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
            raise ValueError(f'Expected mono 16kHz PCM16: {path}')
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2')


def crop(audio, pieces):
    parts = [audio[max(0, round(s*RATE)):min(len(audio), round(e*RATE))] for s, e in pieces]
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def load_entry(root, entry):
    audio = read_wav(root/entry['audio'])
    enroll = {}
    for item in entry['enrollment_intervals']:
        enroll.setdefault(item['speaker'], []).append(crop(audio, [(item['start'], item['end'])]))
    # Canonical order: speakers by ID, references by content hash (independent of enrollment order).
    enroll = {spk: sorted(refs, key=lambda r: hashlib.sha1(r.tobytes()).hexdigest()) for spk, refs in sorted(enroll.items())}
    return {'clip_id': entry['clip_id'], 'audio': audio, 'enroll': enroll, 'targets': entry['targets']}


def subtract(span, others):
    """Parts of span=(s,e) not covered by any interval in others (development experiments only)."""
    pieces = [span]
    for a, b in others:
        nxt = []
        for s, e in pieces:
            if b <= s or a >= e:
                nxt.append((s, e))
            else:
                if a > s:
                    nxt.append((s, a))
                if b < e:
                    nxt.append((b, e))
        pieces = nxt
    return [(s, e) for s, e in pieces if e - s >= .05]


def structure(targets):
    """Zero-gap chains (groups), zero-gap pairs and overlapping pairs, from target times only."""
    n = len(targets)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    abut, overlap = [], []
    for i in range(n):
        for j in range(n):
            if i != j and abs(targets[i]['end'] - targets[j]['start']) < ABUT_TOL:
                abut.append((i, j))
                parent[find(i)] = find(j)
            if i < j and min(targets[i]['end'], targets[j]['end']) - max(targets[i]['start'], targets[j]['start']) > OVERLAP_MIN:
                overlap.append((i, j))
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), abut, overlap


def unit(v):
    return v/np.linalg.norm(v)


def scores_for(embedder, models, clip, pieces_list, min_seconds=.3, prototypes=None, weights=None):
    """Mean over models of cosine(segment crop, speaker prototype). Returns (n, speakers) array."""
    total = np.zeros((len(pieces_list), len(clip['enroll'])))
    crops = [crop(clip['audio'], p) for p in pieces_list]
    wsum = 0.
    for name in models:
        if prototypes is None:
            proto = np.stack([unit(np.mean([embedder.embed(name, r) for r in refs], axis=0)) for refs in clip['enroll'].values()])
        else:
            proto = prototypes[name]
        vectors = np.stack([embedder.embed(name, c, min_seconds) for c in crops])
        w = 1. if weights is None else weights[name]
        total += w*(vectors @ proto.T)
        wsum += w
    return total/wsum


def decode(unary, overlap, abut=(), w_abut=0., w_overlap=10., beam=50000):
    """Exact (frontier DP) maximisation of sum(unary) + w_abut*[same on zero-gap pairs] - w_overlap*[same on overlapping pairs]."""
    n, k = unary.shape
    edges = {}
    for i, j in overlap:
        edges[(min(i, j), max(i, j))] = edges.get((min(i, j), max(i, j)), 0.) - w_overlap
    for i, j in abut:
        edges[(min(i, j), max(i, j))] = edges.get((min(i, j), max(i, j)), 0.) + w_abut
    last = list(range(n))
    for (i, j) in edges:
        last[i] = max(last[i], j)
    states = {(): (0., ())}          # frontier assignment -> (score, full assignment so far)
    frontier = []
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
        if len(nxt) > beam:
            nxt = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:beam])
        states = nxt
    return list(max(states.values(), key=lambda v: v[0])[1])


def joint_choice(unary, targets, w_abut, w_overlap):
    spans = [(t['start'], t['end']) for t in targets]
    _, abut, overlap = structure(targets)
    order = sorted(range(len(spans)), key=lambda i: (spans[i], i))
    pos = {i: p for p, i in enumerate(order)}
    assignment = decode(unary[order], [(pos[i], pos[j]) for i, j in overlap], [(pos[i], pos[j]) for i, j in abut], w_abut, w_overlap)
    return np.array([assignment[pos[i]] for i in range(len(spans))])


def predict(embedder, clip, system, models, w_abut=.2, w_overlap=1., refine=True, margin=.1, min_dur=1., lam=1., tile_seconds=.3, return_scores=False):
    targets = clip['targets']
    speakers = list(clip['enroll'])
    spans = [(t['start'], t['end']) for t in targets]
    pieces = [[s] for s in spans]
    choose = (lambda u: joint_choice(u, targets, w_abut, w_overlap)) if system == 'timing' else (lambda u: u.argmax(axis=1))
    unary = scores_for(embedder, models, clip, pieces, tile_seconds)
    choice = choose(unary)
    if refine:
        # Extend each speaker prototype with long segments whose own audio clearly agrees with the current decision.
        top2 = np.sort(unary, axis=1)[:, -2:]
        confident = [i for i, (s, e) in enumerate(spans)
                     if e - s >= min_dur and choice[i] == unary[i].argmax() and top2[i, -1] - top2[i, 0] >= margin]
        audio = [crop(clip['audio'], p) for p in pieces]
        prototypes = {}
        for name in models:
            rows = []
            for k, refs in enumerate(clip['enroll'].values()):
                total = np.sum([embedder.embed(name, r) for r in refs], axis=0).astype(np.float64)
                for i in confident:
                    if choice[i] == k:
                        total = total + lam*min(spans[i][1]-spans[i][0], 3.)/3.*embedder.embed(name, audio[i])
                rows.append(unit(total))
            prototypes[name] = np.stack(rows)
        unary = scores_for(embedder, models, clip, pieces, tile_seconds, prototypes=prototypes)
        choice = choose(unary)
    result = [{'segment_id': t['segment_id'], 'speaker': speakers[int(c)]} for t, c in zip(targets, choice)]
    if return_scores:
        return result, {'unary': unary, 'speakers': speakers}
    return result
