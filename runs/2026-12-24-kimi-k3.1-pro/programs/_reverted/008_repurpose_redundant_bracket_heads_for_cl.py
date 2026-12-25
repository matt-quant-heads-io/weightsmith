"""v008: Repurpose redundant bracket heads for class-specific capital and punctuation calibration"""
def program(W, cfg, lib):
    import numpy as np
    # Columns 379..382 formerly represented [, ], {, } with the same correction
    # as the shared other column. Reuse them to moderate class-specific tails.
    W['head'][379:383,:]=0
    for b in range(ord('A'),ord('Z')+1):W['head'][379,b]=0.0
    for b in range(ord('0'),ord('9')+1):W['head'][380,b]=0.2
    W['head'][381,10]=0.0;W['head'][381,9]=0.0
    markup=set(map(ord,"[]{}<>|=&;#'*"))
    for b in range(256):
        if 32<=b<127 and not (65<=b<=90) and not (48<=b<=57) and b not in markup:
            # Lowercase and space also have individual heads; zero those here.
            if not (97<=b<=122) and b!=32:W['head'][382,b]=0.2
    # Remaining unsupported bytes (markup, UTF-8, controls) use column 383 at
    # half strength. Explicitly modelled lowercase/space stay on their own rows.
    for b in range(256):
        explicit=(97<=b<=122) or b==32
        special=(65<=b<=90) or (48<=b<=57) or b in (9,10)
        otherpunct=(32<=b<127 and b not in markup and not special and not explicit)
        if not explicit and not special and not otherpunct:W['head'][383,b]=0.5
