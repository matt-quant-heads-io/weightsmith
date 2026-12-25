"""v007: Restore the baseline residual/embedding scale by multiplying all embeddings by sqrt(3); RMSNorm preserves layer-0 normalized inputs while reducing outsized residual-block dominance."""
import math

def program(W, cfg, lib):
    # The identity construction gave each initial token norm sqrt(128), versus
    # roughly sqrt(384) for the baseline Gaussian embeddings.  Restore that
    # residual-stream scale while preserving every learned embedding direction.
    W['emb'] *= math.sqrt(3.0)
