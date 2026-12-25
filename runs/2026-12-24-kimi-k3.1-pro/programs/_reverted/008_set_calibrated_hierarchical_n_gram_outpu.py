"""v008: Set calibrated hierarchical n-gram output strength to two"""
def program(W, cfg, lib):
    # Match the best earlier output strength now that gates use long-context scale.
    for i in range(cfg.n_layer):W[f'L{i}.w2']*=4.0/3.0
