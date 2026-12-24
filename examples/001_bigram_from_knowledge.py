"""Example program: a bigram model written from general knowledge of English.

No corpus statistics: the frequencies below are the textbook English letter
order (etaoin shrdlu...) plus a few rules everyone knows about Wikipedia
markup. It only uses the embedding and the unembedding: dims 0-255 of the
residual stream hold a one-hot copy of the current byte, and `head` maps
"current byte" to "log-odds of the next byte".
"""

import math
import string


def program(W, cfg, lib):
    assert cfg.d_model >= 256, "this example needs d_model >= 256"
    # residual dims 0..255 = one-hot of the current byte
    for b in range(256):
        W["emb"][b, b] = 1.0

    # unigram prior in the head bias: English letters by the classic order, then the rest
    order = "etaoinshrdlcumwfgypbvkjxqz"
    prior = {lib.b(" "): 0.17}
    for r, ch in enumerate(order):
        p = 0.6 * 0.88 ** r * 0.11
        prior[lib.b(ch)] = p
        prior[lib.b(ch.upper())] = p * 0.08
    for ch in ".,'[]|=<>&;:-()\n0123456789\"":
        prior[lib.b(ch)] = 0.006
    for b in range(256):
        W["head_b"][b] = lib.logit(prior.get(b, 1e-4))
    W["head_b"][lib.BOS] = -30.0  # never predict BOS

    H = W["head"]  # [current byte, next byte] -> added log-odds
    letters = string.ascii_letters
    vowels = "aeiou"

    def bump(cur, nxts, v):
        for c in cur:
            for n in nxts:
                H[lib.b(c), lib.b(n)] += v

    bump(string.ascii_lowercase, string.ascii_lowercase, 1.2)   # words continue
    bump(string.ascii_lowercase, " ,.", 0.9)                     # or end
    bump(string.ascii_lowercase, string.ascii_uppercase, -2.5)  # rarely camelCase
    bump(string.ascii_uppercase, string.ascii_lowercase, 2.0)   # Capitalised words
    bump("bcdfghjklmnpqrstvwxyz", vowels, 0.8)                  # consonant -> vowel
    bump(vowels, "bcdfghjklmnpqrstvwxyz", 0.5)
    bump("q", "u", 6.0)
    bump("t", "h", 1.5); bump("h", "e", 1.2); bump("i", "n", 0.8); bump("n", "gd", 0.8)
    bump(" ", "tTaAoOsSwWiIcCbBpPfFmMhH", 1.0)                  # common word starts
    bump(" ", " ", -3.0)
    bump(".,;:", " ", 3.5)
    bump(". ", string.ascii_uppercase, 1.5)
    bump("[", "[", 3.0); bump("]", "]", 3.0); bump("]", " .,", 1.0)
    bump("[", string.ascii_uppercase, 1.0)
    bump("{", "{", 3.0); bump("}", "}", 3.0)
    bump("'", "'", 2.5)
    bump("&", "a", 1.5)                                         # &amp;
    bump("<", "/ti", 1.5)
    bump("0123456789", "0123456789", 2.0)
    bump("\n", "*=:{|[" + string.ascii_uppercase, 1.5)
