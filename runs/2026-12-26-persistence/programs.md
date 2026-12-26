# Weight programs for the protection study

The [replay bundle](decision.json) has four parts. A starts from ordinary initialization. K and P use the original program. S uses the shared scaffold. Apply the matcher to get L or the gate to get G. Apply both edits for H and U. [Read the original prompts](prompts.md).

## Original Kimi recipe

Matrices in scope include `emb`, `head`, `L0.wq`, `L0.wk`, `L0.wv`, `L0.wo`, `L1.wq`, `L1.wk`, `L1.wv`, `L1.wo`.

```python
E = W['emb']
E[:, 63] = 1.0
raw = E[:, 0:64].copy()
for name in ['L0.wq','L0.wk','L0.wv','L0.wo','L1.wq','L1.wk','L1.wv','L1.wo']:
    W[name][:] = 0.0
# Seven previous-position heads and one exactly uniform reference head.
for h in range(7):
    for j in range(32):
        th = 10000.0 ** (-2.0*j/64.0)
        a = -0.5*th
        b = 0.5*th
        W['L0.wq'][63, 64*h+2*j] = np.cos(a)/np.sqrt(32.0)
        W['L0.wq'][63, 64*h+2*j+1] = np.sin(a)/np.sqrt(32.0)
        W['L0.wk'][63, 64*h+2*j] = np.cos(b)/np.sqrt(32.0)
        W['L0.wk'][63, 64*h+2*j+1] = np.sin(b)/np.sqrt(32.0)
for h in range(8):
    W['L0.wv'][0:64, 64*h:64*h+64] = np.eye(64)
    W['L0.wo'][64*h:64*h+64, 64:128] = (-7.0 if h == 7 else 1.0)*np.eye(64)
# Match the current token against the previous-token code at successors.
# Low RoPE frequencies preserve matches over long gaps.
for h in range(7):
    for j in range(20, 32):
        c = j - 20
        W['L1.wq'][c, 64*h+2*j] = 1.0
        W['L1.wq'][c, 64*h+2*j+1] = 0.0
        W['L1.wk'][64+c, 64*h+2*j] = 1.0
        W['L1.wk'][64+c, 64*h+2*j+1] = 0.0
for h in range(8):
    W['L1.wv'][0:64, 64*h:64*h+64] = np.eye(64)
    W['L1.wo'][64*h:64*h+64, 128:192] = (-7.0 if h == 7 else 1.0)*np.eye(64)
W['head'][:] = 0.0
W['head'][128:192, :] = 300.0*raw.T/64.0
```

Matrices in scope include `head`.

```python
W['head'][:] *= 0.01
```

## Shared scaffold written for this experiment

Matrices in scope include `emb`, `head`, `L1.w1`, `L1.w2`, `L0.wq`, `L0.wk`, `L0.wv`, `L0.wo`, `L1.wq`, `L1.wk`, `L1.wv`, `L1.wo`.

```python
# Signed token codes, a constant, two time shifts, a retrieval bus and an output bus.
W['emb'][:, :48] = np.where(W['emb'][:, :48] >= 0, 1., -1.)
W['emb'][:,48] = 1.
W['emb'][:,49:193] = 0.
for l in ['L0.', 'L1.']:
    for m in ['wq','wk','wv']:
        W[l+m][:,:128] = 0.
    W[l+'wo'][:128,:] = 0.
for h in range(2):
    # Six high-frequency rotary pairs concentrate attention near lag one or two.
    for j in range(6):
        angle = (h+1)*10000.0**(-2*j/64)
        W['L0.wq'][48,64*h+2*j] = np.cos(angle)
        W['L0.wq'][48,64*h+2*j+1] = -np.sin(angle)
        W['L0.wk'][48,64*h+2*j] = 1.
    W['L0.wv'][:24,64*h:64*h+24] = np.eye(24)
    W['L0.wo'][64*h:64*h+24,49+24*h:73+24*h] = np.eye(24)
    W['L1.wv'][:48,64*h:64*h+48] = np.eye(48)
    W['L1.wo'][64*h:64*h+48,97:145] = (1.-2.*h)*np.eye(48)
# Match one previous token and center retrieved values by subtracting the uniform head.
W['L1.wq'][:24,40:64] = np.eye(24)
W['L1.wk'][49:73,40:64] = np.eye(24)
# A signed pair of squared ReLUs is linear in the signal when both branches are active.
W['L1.w1'][:,:96] = 0.
W['L1.w1'][97:145,:48] = np.eye(48)
W['L1.w1'][97:145,48:96] = -np.eye(48)
W['L1.w1'][48,:96] = 3.
W['L1.w2'][:96,:] = 0.
W['L1.w2'][:48,145:193] = np.eye(48)/12.
W['L1.w2'][48:96,145:193] = -np.eye(48)/12.
W['head'][145:193,:] = 0.06*W['emb'][:,:48].T
```

## Kimi’s two-token matcher

Matrices in scope include `L1.wq`, `L1.wk`.

```python
# Two-token matching on the sixteen slowest rotary pairs.  Each pair
# carries one coordinate of the previous-token code and one of the
# current-token code; the successor key carries the corresponding
# two-back and one-back codes.  Ignoring the fastest pairs reduces
# phase drift at long gaps while retaining 32 bits of pair evidence.
W['L1.wq'][:, :64] = 0.
W['L1.wk'][:, :64] = 0.
for i in range(16):
    c = 32 + 2*i
    W['L1.wq'][i, c] = 1.
    W['L1.wq'][49+i, c+1] = 1.
    W['L1.wk'][49+i, c] = 1.
    W['L1.wk'][73+i, c+1] = 1.
```

## Kimi’s readout gate

Matrices in scope include `L1.w1`, `L1.w2`.

```python
# Diffuse mean of N independent bipolar codes has RMS 1/sqrt(N).
# At the 1024-token context limit this is 1/32, used as a symmetric dead zone.
# Outside it, paired squared ReLUs implement sign(x)*(|x|-t)^2/(1-t)^2,
# hence exact zero near zero and exact preservation of clean +/-1 retrievals.
t = 1.0 / 32.0
gain = 1.0 / ((1.0 - t) * (1.0 - t))
W['L1.w1'][:, :96] = 0.
W['L1.w2'][:96, :] = 0.
for i in range(48):
    W['L1.w1'][97 + i, i] = 1.
    W['L1.w1'][48, i] = -t
    W['L1.w1'][97 + i, 48 + i] = -1.
    W['L1.w1'][48, 48 + i] = -t
    W['L1.w2'][i, 145 + i] = gain
    W['L1.w2'][48 + i, 145 + i] = -gain
```
