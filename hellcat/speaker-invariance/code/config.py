"""Frozen settings. Everything here was chosen on the Starter set (data/ami/prepared) before the
held-out set was scored. See README.md for how each value was chosen."""

# campplus is left out: with this frontend it scored near chance on the Starter set (21/70 Main).
MODELS6 = ['resnet34', 'resnet152', 'resnet221', 'resnet293', 'ecapa1024', 'dfresnet114']

# Shared: crops shorter than 2 s are repeated up to 2 s before embedding; one round of prototype
# extension with segments >= 1 s whose own score margin is >= 0.1 (weight min(duration, 3 s)/3 s each).
_SHARED = {'models': MODELS6, 'tile_seconds': 2., 'refine': True, 'margin': .1, 'min_dur': 1., 'lam': 1.}

FROZEN = {
    # Each segment on its own audio; the other segments' times are not used.
    'acoustic': dict(_SHARED),
    # Same scores + "overlapping targets are different speakers" (penalty 1.0) and
    # "a target starting exactly at another's end continues the turn" (bonus 0.2), decoded jointly.
    'timing': dict(_SHARED, w_abut=.2, w_overlap=1.),
}
