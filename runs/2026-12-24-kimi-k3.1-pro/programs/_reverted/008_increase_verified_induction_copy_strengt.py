"""v008: Increase verified induction-copy strength threefold"""
def program(W, cfg, lib):
    # Stronger local successor copying after verifying correct source matches.
    W['L1.wo'] *= 3.0
