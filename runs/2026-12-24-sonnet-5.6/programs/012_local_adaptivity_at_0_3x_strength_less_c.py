"""v012: local adaptivity at 0.3x strength (less code-overlap noise)"""

def program(W, cfg, lib):
    W['L2.wo'] *= 0.3
