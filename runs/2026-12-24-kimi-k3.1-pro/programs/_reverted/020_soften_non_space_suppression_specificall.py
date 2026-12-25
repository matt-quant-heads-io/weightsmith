"""v020: Soften non-space suppression specifically on confident word-ending neurons"""
def program(W, cfg, lib):
    # Space is output feature 26, hence residual/head row 352+26=378.
    for layer in range(cfg.n_layer):
        w2=W[f'L{layer}.w2']
        mask=w2[:,378]>.20
        w2[mask,383]*=.5
