"""v026: Add weak adaptive bigram induction for local lowercase continuations"""
def program(W, cfg, lib):
    import numpy as np
    rng=lib.rng(2027);chars=list('abcdefghijklmnopqrstuvwxyz')+[' ','\n','[',']','{','}'];outchars=list('abcdefghijklmnopqrstuvwxyz')+[' ']
    freq={'e':12.7,'t':9.1,'a':8.2,'o':7.5,'i':7,'n':6.7,'s':6.3,'h':6.1,'r':6,'d':4.3,'l':4,'c':2.8,'u':2.8,'m':2.4,'w':2.4,'f':2.2,'g':2,'y':2,'p':1.9,'b':1.5,'v':1,'k':.8,'j':.2,'x':.2,'q':.1,'z':.1,' ':18}
    u=np.array([freq[c] for c in outchars],float);u/=u.sum()
    for M in ('wq','wk','wv','wo'):W['L3.'+M].fill(0)
    for h in range(6):
        ca=rng.choice(np.array([-1.,1.]),size=(32,4));cb=rng.choice(np.array([-1.,1.]),size=(256,4));cs=rng.choice(np.array([-1.,1.]),size=(256,8))
        q=np.zeros((384,64));k=np.zeros((384,64));v=np.zeros((384,64))
        for a in range(32):
            for j in range(4):q[257+a,48+2*j]=ca[a,j]/1.49;k[289+a,48+2*j]=ca[a,j]/1.49
        for b in range(256):
            for j in range(4):q[b,56+2*j]=cb[b,j]/19.35
            for j in range(8):q[b,32+2*j]=cs[b,j]/19.35;k[b,32+2*j]=-cs[b,j]/19.35
        for j,ch in enumerate(chars):
            code=cb[ord(ch.lower())] if 'a'<=ch<='z' else cb[ord(ch)]
            for z in range(4):k[257+j,56+2*z]=code[z]/1.49
        for b,ch in enumerate(map(ord,outchars)):v[b,j]=1/19.35
        for j in range(27):v[256,j]=-u[j]/1.935
        W['L3.wq'][:,64*h:64*h+64]=q;W['L3.wk'][:,64*h:64*h+64]=k;W['L3.wv'][:,64*h:64*h+64]=v
        for j in range(27):W['L3.wo'][64*h+j,352+j]=.01
