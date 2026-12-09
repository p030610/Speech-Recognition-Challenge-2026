"""Starter-set development only: extra variant sets for dev_check2.py."""


def tile(T, A):
    out = {'timing frozen': ('timing', T), 'acoustic frozen': ('acoustic', A)}
    for sec in (.5, 1., 2., 3.):
        out[f'timing tile{sec}'] = ('timing', dict(T, tile_seconds=sec))
        out[f'acoustic tile{sec}'] = ('acoustic', dict(A, tile_seconds=sec))
    return out


def final(T, A):
    T, A = dict(T, tile_seconds=2.), dict(A, tile_seconds=2.)
    out = {'timing tile2': ('timing', T), 'acoustic tile2': ('acoustic', A),
           'timing tile2 no-refine': ('timing', dict(T, refine=False)), 'acoustic tile2 no-refine': ('acoustic', dict(A, refine=False))}
    for w in (0., .1, .3, .5):
        out[f'timing tile2 abut{w}'] = ('timing', dict(T, w_abut=w))
    for w in (.3, .5, 2., 10.):
        out[f'timing tile2 overlap{w}'] = ('timing', dict(T, w_overlap=w))
    for margin, min_dur, lam in ((.05, 1., 1.), (.2, 1., 1.), (.1, 2., 1.), (.1, 1., .5), (.1, 1., 2.)):
        out[f'timing tile2 refine margin{margin} mindur{min_dur} lam{lam}'] = ('timing', dict(T, margin=margin, min_dur=min_dur, lam=lam))
    return out


VARIANTS = {'tile': tile, 'final': final}
