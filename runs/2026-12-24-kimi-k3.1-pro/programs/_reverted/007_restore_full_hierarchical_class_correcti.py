"""v007: Restore full hierarchical class corrections with calibrated long-context gates"""
def program(W, cfg, lib):
    # Restore the original within/boundary class correction strength wherever the
    # previous program attenuated it (all nonzero shared-other columns).
    for i in range(cfg.n_layer):
        W[f'L{i}.w2'][:,383] /= .15
