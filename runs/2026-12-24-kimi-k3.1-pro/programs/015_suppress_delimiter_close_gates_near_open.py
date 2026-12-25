"""v015: Suppress delimiter-close gates near opening delimiters"""
def program(W, cfg, lib):
    # Suppress premature closing predictions for three bytes after an opening.
    for base,op,idx in [(0,'[',27),(3,'{',29)]:
        for n in range(base,base+3):
            W['L5.w1'][ord(op),n]=-20.0
            for st in (257,289,321):W['L5.w1'][st+idx,n]=-20.0
