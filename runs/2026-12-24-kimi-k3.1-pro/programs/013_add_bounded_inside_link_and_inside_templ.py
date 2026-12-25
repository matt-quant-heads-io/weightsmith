"""v013: Add bounded inside-link and inside-template state circuits for closing delimiters"""
def program(W, cfg, lib):
    import numpy as np
    for M in ('wq','wk','wv','wo'):W['L1.'+M].fill(0)
    # Two delimiter-sum attention heads: brackets and braces.
    for h,(op,cl,statedim) in enumerate([('[',']',351),('{','}',350)]):
        q=np.zeros(64);q[56:64]=1.0  # lowest four rotary frequencies
        for b in range(256):
            W['L1.wq'][b,64*h:64*h+64]=q/19.35
            sign=1 if b in (ord(op),ord(cl)) else -1
            W['L1.wk'][b,64*h:64*h+64]=sign*q/19.35
        W['L1.wv'][ord(op),64*h]=.1
        W['L1.wv'][ord(cl),64*h]=-.1
        W['L1.wo'][64*h,statedim]=1.0
    # Bounded positive gates: f(x)=ReLU(x)^2-2ReLU(x-1)^2+ReLU(x-2)^2.
    # f is zero for x<=0 and saturates at 2 for x>=2.
    for k,(statedim,targetdim) in enumerate([(351,380),(350,382)]):
        base=k*3
        for j,coeff in enumerate((1.,-2.,1.)):
            n=base+j
            W['L5.w1'][:,n]=0;W['L5.w2'][n,:]=0
            W['L5.w1'][statedim,n]=3.0
            W['L5.w1'][256,n]=-j/1.935
            W['L5.w2'][n,targetdim]=coeff*.4
