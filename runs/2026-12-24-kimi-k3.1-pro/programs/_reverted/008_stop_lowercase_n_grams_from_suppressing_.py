"""v008: Stop lowercase n-grams from suppressing all unsupported byte classes"""
def program(W, cfg, lib):
    # Do not let a lowercase-only lexicon suppress capitals, digits, punctuation,
    # newlines or UTF-8. Keep corrections on its explicitly modelled characters.
    for i in range(cfg.n_layer):
        W[f'L{i}.w2'][:, 383] = 0.0
