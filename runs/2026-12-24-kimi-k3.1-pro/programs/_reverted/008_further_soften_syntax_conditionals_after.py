"""v008: Further soften syntax conditionals after rare-tail losses remain high"""
def program(W, cfg, lib):
    import numpy as np
    for ch in list("[]{}<>&=|'*.,):-/\n")+list('0123456789'):
        b=ord(ch);z=W['head'][b,:256].astype(float)*np.sqrt(384.)
        p=np.exp(z-z.max());p/=p.sum();p=np.sqrt(np.maximum(p,1e-15));p/=p.sum()
        W['head'][b,:256]=(np.log(p)/np.sqrt(384.)).astype(np.float32)
