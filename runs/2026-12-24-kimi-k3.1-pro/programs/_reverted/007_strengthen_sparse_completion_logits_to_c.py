"""v007: Strengthen sparse completion logits to compensate for attenuated gates"""
def program(W, cfg, lib):
    # Sparse rules preserve unsupported classes, so stronger activation is safe.
    # Compensate for attention dilution and squared-ReLU gate attenuation.
    W['L0.w2'] *= 4.0
