"""Check channel connectivity and observe both residual writes on real inputs."""

import torch

from wsp.model import wsp_views


def intervals(active):
    """Summarize active coordinates as half-open spans, clipping verbose patterns."""
    y = torch.cat([active.new_zeros(1), active, active.new_zeros(1)]).long().diff()
    spans = list(zip((y > 0).nonzero().flatten().tolist(), (y < 0).nonzero().flatten().tolist(), strict=True))
    return dict(count=int(active.sum()), ranges=spans[:12], more=len(spans) > 12)


@torch.no_grad()
def connections(trainer, layer):
    """V output columns feed O input rows. Structural checks do not depend on the inputs."""
    weights = wsp_views(trainer.net, trainer.cfg)
    inputs = weights[f"L{layer}.wv"].ne(0).any(0)
    out = weights[f"L{layer}.wo"].ne(0)
    return dict(
        v_writes=intervals(inputs),
        o_reads=intervals(out.any(1)),
        connected=intervals(inputs & out.any(1)),
        o_writes=intervals(out.any(0)),
        layout="For head feature h and residual channel d, write wo[h,d]. The first axis must match a nonzero wv column.",
    )


@torch.no_grad()
def trace(trainer, tokens, layer, start=0, width=12):
    net = trainer.net
    if not 0 <= layer < len(net.blocks) or not 0 <= start < trainer.cfg.d_model or not 1 <= width <= 32:
        raise ValueError("invalid trace request")
    x = net.emb(torch.tensor([tokens], device=trainer.device))
    for i in range(layer):
        x = net.blocks[i](x)
    writes = {}

    def capture(name):
        def save(module, inputs, output):
            v = output[0]
            writes[name] = dict(
                active=intervals(v.ne(0).any(0)),
                rms=float(v.square().mean().sqrt()),
                final_window=v[-1, start : start + width].tolist(),
            )

        return save

    block = net.blocks[layer]
    hooks = [
        block.proj.register_forward_hook(capture("attention")),
        block.out.register_forward_hook(capture("mlp")),
    ]
    try:
        after = block(x)
    finally:
        for handle in hooks:
            handle.remove()
    last = after[0, -1]
    return dict(
        layer=layer,
        wiring=connections(trainer, layer),
        writes=writes,
        start=start,
        before=x[0, -1, start : start + width].tolist(),
        after=last[start : start + width].tolist(),
    )
