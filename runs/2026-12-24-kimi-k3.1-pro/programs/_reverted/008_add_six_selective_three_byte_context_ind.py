"""v008: Add six selective three-byte-context induction heads for repeated words"""
def program(W, cfg, lib):
    import numpy as np
    rng=lib.rng(3031)
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}']
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ','[',']','{','}']
    freq={'e':12.7,'t':9.1,'a':8.2,'o':7.5,'i':7,'n':6.7,'s':6.3,'h':6.1,'r':6,'d':4.3,'l':4,'c':2.8,'u':2.8,'m':2.4,'w':2.4,'f':2.2,'g':2,'y':2,'p':1.9,'b':1.5,'v':1,'k':.8,'j':.2,'x':.2,'q':.1,'z':.1,' ':18,'[':.5,']':.5,'{':.2,'}':.2}
    u=np.array([freq[c] for c in outchars],float);u/=u.sum()
    for M in ('wq','wk','wv','wo','w1','w2'):W['L2.'+M].fill(0)
    for h in range(6):
        ca=rng.normal(size=(32,4));cb=rng.normal(size=(32,4));cc=rng.normal(size=(256,4))
        cs=rng.choice(np.array([-1.,1.]),size=(256,8))
        q=np.zeros((384,64));k=np.zeros((384,64));v=np.zeros((384,64))
        # Three four-dimensional context codes in low-frequency pairs 24..29.
        for a in range(32):
            q[289+a,48:52]=ca[a]/1.49       # query t-3
            k[321+a,48:52]=ca[a]/1.49       # key   s-3 (31 dims; last unused)
            q[257+a,52:56]=cb[a]/1.49       # query t-2
            k[289+a,52:56]=cb[a]/1.49       # key   s-2
        for b in range(256):
            q[b,56:60]=cc[b]/19.35          # query t-1
            q[b,32:40]=1.5*cs[b]/19.35
            k[b,32:40]=-1.5*cs[b]/19.35
        for j,ch in enumerate(chars):
            code=cc[ord(ch.lower())] if 'a'<=ch<='z' else cc[ord(ch)]
            k[257+j,56:60]=code/1.49        # key s-1
        for b,ch in enumerate(map(ord,outchars)):
            v[b,j]=1/19.35
        for j in range(31):v[256,j]=-u[j]/1.935
        W['L2.wq'][:,64*h:64*h+64]=q;W['L2.wk'][:,64*h:64*h+64]=k;W['L2.wv'][:,64*h:64*h+64]=v
        for j in range(31):W['L2.wo'][64*h+j,352+j]=.05
