"""v017: Add exact entity terminators and correct delimiter-opening context indices"""
def program(W, cfg, lib):
    import numpy as np
    # Preserve the old '{' correction through shared-other; use its row for ';'.
    W['head'][383,ord('{')]=1.0;W['head'][383,ord(';')]=0.0
    W['head'][381,:]=0;W['head'][381,ord(';')]=1.0
    # Replace the unused newline input feature (index 27) by ampersand.
    for h in range(3):
        W['L0.wv'][10,64*h+27]=0.0
        W['L0.wv'][ord('&'),64*h+27]=1/np.sqrt(384/1.01)
    # Correct opening suppression indices: [=28, {=30 in the original code.
    for n in range(3):
        for st in (257,289,321):
            W['L5.w1'][st+27,n]=0;W['L5.w1'][st+28,n]=-20
    for n in range(3,6):
        for st in (257,289,321):
            W['L5.w1'][st+29,n]=0;W['L5.w1'][st+30,n]=-20
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','&','[',']','{','}'];ci={c:j for j,c in enumerate(chars)}
    for n,ctx in zip((6,7,8),('&lt','&gt','&amp')):
        W['L5.w1'][:,n]=0;W['L5.w2'][n,:]=0;L=len(ctx)
        for k,ch in enumerate(ctx):
            lag=L-1-k
            if lag==0:W['L5.w1'][ord(ch),n]=1/19.35
            else:W['L5.w1'][257+32*(lag-1)+ci[ch],n]=1/1.22
        W['L5.w1'][256,n]=-(L-.5)/1.935
        # A strong but finite odds correction for the nearly certain semicolon.
        z=W['head'][ord(ctx[-1]),:256].astype(float)*np.sqrt(384.);p=np.exp(z-z.max());p/=p.sum()
        old=p[ord(';')];boost=np.log(.96/.04)-np.log(old/(1-old))
        W['L5.w2'][n,381]=np.clip(boost,-6,6)*(4*np.sqrt(1.03)/np.sqrt(384.))
