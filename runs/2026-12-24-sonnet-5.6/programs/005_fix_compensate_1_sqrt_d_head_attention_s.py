"""v005: fix: compensate 1/sqrt(d_head) attention scaling in L0 shift heads and L1 induction heads"""

def program(W, cfg, lib):
    W['L0.wq'] *= 4.0
    W['L1.wq'] *= 32**0.5
