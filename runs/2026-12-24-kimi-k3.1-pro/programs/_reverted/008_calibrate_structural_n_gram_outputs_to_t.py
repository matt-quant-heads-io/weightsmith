"""v008: Calibrate structural n-gram outputs to their intended odds"""
def program(W, cfg, lib):
    # With calibrated gates, strength 2 squares each intended odds ratio.
    W['L0.w2'] *= .5
