"""v019: test: induction BOS thresholds (L1 and L2 long heads) x1.15"""

def program(W, cfg, lib):
    W['L1.wq'][288] *= 1.15
    W['L2.wq'][288, 96:] *= 1.15
