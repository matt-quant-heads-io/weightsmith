"""v009: sharpen L1 induction heads x1.5 (scales BOS threshold consistently)"""

def program(W, cfg, lib):
    W['L1.wq'] *= 1.5
