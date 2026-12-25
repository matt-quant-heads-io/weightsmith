"""v007: Test stronger n-gram residual corrections to diagnose under-calibration"""
def program(W, cfg, lib):
    # Increase all hierarchical n-gram logit corrections. The detector signs are
    # stable across layers, but residual RMS growth makes later gates weaker.
    for i in range(cfg.n_layer):
        W[f'L{i}.w2'] *= 2.0
