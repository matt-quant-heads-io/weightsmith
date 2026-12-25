"""v006: Sharpen all offset heads with two high-frequency RoPE pairs"""
def program(W, cfg, lib):
    import numpy as np
    # Two highest rotary pairs give a larger target-vs-neighbour logit gap.
    for h,offset in enumerate((1,2,3)):
        q=np.zeros(64);k=np.zeros(64)
        for j in range(2):
            theta=10000.0**(-2.0*j/64.0)
            q[2*j]=1.;k[2*j]=np.cos(offset*theta);k[2*j+1]=np.sin(offset*theta)
        for b in range(256):
            W['L0.wq'][b,64*h:64*h+64]=q
            W['L0.wk'][b,64*h:64*h+64]=k
