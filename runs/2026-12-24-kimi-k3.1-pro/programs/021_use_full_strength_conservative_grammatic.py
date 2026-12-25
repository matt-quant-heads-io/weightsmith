"""v021: Use full-strength conservative grammatical transition corrections"""
def program(W, cfg, lib):
    # Grammar neurons occupy the late block beginning at neuron 8.
    W['L5.w2'][8:8+48] *= 2.0
