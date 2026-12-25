"""v006: Build six hashed bigram-induction heads with self-exclusion and centered successor values"""
def program(W, cfg, lib):
    import numpy as np
    rng=lib.rng(2027)
    chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}']
    outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ','[',']','{','}']
    # Broad background successor distribution used only to center attention values.
    freq={'e':12.7,'t':9.1,'a':8.2,'o':7.5,'i':7,'n':6.7,'s':6.3,'h':6.1,'r':6,
          'd':4.3,'l':4,'c':2.8,'u':2.8,'m':2.4,'w':2.4,'f':2.2,'g':2,'y':2,
          'p':1.9,'b':1.5,'v':1,'k':.8,'j':.2,'x':.2,'q':.1,'z':.1,' ':18,
          '[':.5,']':.5,'{':.2,'}':.2}
    u=np.array([freq[c] for c in outchars],dtype=float);u/=u.sum()
    for M in ('wq','wk','wv','wo','w1','w2'):W['L1.'+M].fill(0)
    for h in range(6):
        # Independent random projections are fixed hash codes, not fitted weights.
        ca=rng.choice(np.array([-1.,1.]),size=(32,4))
        cb=rng.choice(np.array([-1.,1.]),size=(256,4))
        cs=rng.choice(np.array([-1.,1.]),size=(256,8))
        q=np.zeros((384,64));k=np.zeros((384,64));v=np.zeros((384,64))
        # Context code occupies rotary pairs 24..31 (coordinates 48..63), where
        # rotation is nearly invariant over the 512-byte context.
        for a in range(32):
            for j in range(4):
                q[257+a,48+2*j]=ca[a,j]       # query: byte t-2
                k[289+a,48+2*j]=ca[a,j]       # key:   byte s-2
                q[257+a,56+2*(j-4)] if False else 0
        for b in range(256):
            for j in range(4):
                if b<256: q[b,56+2*j]=cb[b,j] # query: byte t-1
            for j in range(8):
                q[b,32+2*j]=cs[b,j]           # self-exclusion query
                k[b,32+2*j]=-cs[b,j]          # negative current successor key
        for b,ch in enumerate(chars):
            for j in range(4):
                k[257+b,56+2*j]=cb[ord(ch),j] # key: byte s-1
                if 'a'<=ch<='z':k[257+b,56+2*j]=cb[ord(ch),j]
        # Correct second-context key for uppercase as the same case-insensitive code.
        for j,ch in enumerate(chars):
            code=cb[ord(ch.lower())] if 'a'<=ch<='z' else cb[ord(ch)]
            for z in range(4):k[257+j,56+2*z]=code[z]
        # Value = successor one-hot - background. Source current-byte rows.
        hcur=19.35;hc=1.935
        for b in range(256):
            if chr(b) in outchars:
                j=outchars.index(chr(b));v[b,j]+=1/hcur
        v[256,:31]=-u[:,None].ravel()[:,None].reshape(1,31)/hc if False else 0
        for j in range(31):v[256,j]=-u[j]/hc
        W['L1.wq'][:,64*h:64*h+64]=q
        W['L1.wk'][:,64*h:64*h+64]=k
        W['L1.wv'][:,64*h:64*h+64]=v
        for j in range(31):W['L1.wo'][64*h+j,352+j]=.03
