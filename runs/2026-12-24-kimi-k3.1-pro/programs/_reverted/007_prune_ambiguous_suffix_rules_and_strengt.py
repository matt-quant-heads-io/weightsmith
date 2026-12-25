"""v007: Prune ambiguous suffix rules and strengthen high-precision word completions"""
def program(W, cfg, lib):
    import numpy as np
    keep={
      'th','the',' the','and',' and','to',' to','of',' of','is',' is','was','for',
      'will','with',' wit','from','that','this','they','were','have','hav',
      'ing','tio','atio','ment','ness','less','able','ible','ally','whic','hich',
      'woul','ould','shou','houl','abou','bout','thei','heir','ion',
      'ick','ack','ock','ess','ass','oss'
    }
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}']
    for n in range(cfg.d_mlp):
        w1=W['L0.w1']
        if not np.any(W['L0.w2'][n]): continue
        L=int(round(-float(w1[256,n])*1.935+.5)); ctx=['?']*L
        for k in range(L):
            lag=L-1-k
            if lag==0:
                ids=np.flatnonzero(abs(w1[:97,n])>1e-8)
                lower=[i for i in ids if 97<=i<=122]
                if lower:ctx[k]=chr(lower[0])
                elif 32 in ids:ctx[k]=' '
            else:
                st=257+32*(lag-1);en=st+(32 if lag<3 else 31)
                ids=np.flatnonzero(abs(w1[st:en,n])>1e-8)
                if len(ids):ctx[k]=chars[ids[0]]
        ctx=''.join(ctx)
        if ctx in keep:
            W['L0.w2'][n]*=2.0
        else:
            W['L0.w2'][n]=0
