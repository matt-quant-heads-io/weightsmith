"""v007: Normalize induction Q/K inputs so both bytes in each context contribute equally"""
def program(W, cfg, lib):
    # Equalize the physical RMS-normalized amplitudes of current and stored bytes.
    W['L1.wq'][:256,:] /= 19.35
    W['L1.wq'][257:289,:] /= 1.49
    W['L1.wk'][:256,:] /= 19.35
    W['L1.wk'][257:321,:] /= 1.49
