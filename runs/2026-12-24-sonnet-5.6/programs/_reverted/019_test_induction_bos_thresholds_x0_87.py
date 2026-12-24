"""v019: test: induction BOS thresholds x0.87"""

def program(W, cfg, lib):
    W['L1.wq'][288] *= 0.87
    W['L2.wq'][288, 96:] *= 0.87
