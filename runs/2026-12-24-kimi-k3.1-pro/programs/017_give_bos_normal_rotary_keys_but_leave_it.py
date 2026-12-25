"""v017: Give BOS normal rotary keys but leave its values zero"""
def program(W, cfg, lib):
    for h in range(3):W['L0.wk'][256,64*h:64*h+64]=W['L0.wk'][97,64*h:64*h+64]
