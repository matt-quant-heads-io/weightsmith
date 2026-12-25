"""v009: Prune speculative tag chains, retaining only unambiguous entity terminators"""
def program(W, cfg, lib):
    # The first three neurons are &lt, &gt and &amp terminators.
    W['L0.w2'][3:,:]=0
