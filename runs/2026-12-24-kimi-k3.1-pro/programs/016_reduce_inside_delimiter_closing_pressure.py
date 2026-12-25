"""v016: Reduce inside-delimiter closing pressure to avoid distorting ordinary link text"""
def program(W, cfg, lib):
    # Reduce closing-delimiter logit pressure throughout the body of a link.
    for n in range(6):W['L5.w2'][n]*=.1
