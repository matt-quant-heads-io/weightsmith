"""v015: clip n-gram neurons' negative deltas at -2.5 (less certainty about unseen continuations)"""

import numpy as np
def program(W, cfg, lib):
    base = cfg.d_mlp - 256
    for l in range(4):
        n = cfg.d_mlp if l < 3 else base
        W['L%d.w2'%l][:n] = np.maximum(W['L%d.w2'%l][:n], -2.5)
