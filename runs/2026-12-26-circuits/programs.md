# The two selected programs

Kimi wrote these numeric programs. WeightSmith supplies only the named arrays, a restricted numeric language and the forward passes. See [the original prompts](prompts.md) and [replay instructions](../../experiments/CIRCUITS.md).

## LM50

Trial 2 · [Replay file](lm50/decision.json)

```json
{"kind": "program", "names": ["emb", "head", "L0.wq", "L0.wk", "L0.wv", "L0.wo", "L1.wq", "L1.wk", "L1.wv", "L1.wo"]}
```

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

```json
{"kind": "program", "names": ["head"]}
```

```python
W['head'][:] *= 0.01
```

## Sudoku

Trial 1 · [Replay file](sudoku/decision.json)

```json
{"width": 160, "heads": [3, 3, 0], "hidden": [36, 72, 27], "loops": 100}
```

```python
D = 160
C0 = 0
A0 = 9
S0 = 18
S1 = 27
P0 = 54
POS = 63
# Token states: C are candidates, A are fixed or solved assignments.
for d in range(9):
    W['emb'][0, C0+d] = 1.0
for t in range(1,10):
    W['emb'][t, C0+t-1] = 1.0
    W['emb'][t, A0+t-1] = 1.0
for i in range(81):
    W['pos'][i, POS+i] = 1.0
# Attention head unit maps.
for i in range(81):
    r = i // 9
    c = i % 9
    units = [r, c, (r//3)*3 + c//3]
    for h in range(3):
        u = units[h]
        W['L0.q'][POS+i, 16*h+u] = 10.0
        W['L0.k'][POS+i, 16*h+u] = 10.0
        W['L1.q'][POS+i, 16*h+u] = 10.0
        W['L1.k'][POS+i, 16*h+u] = 10.0
for h in range(3):
    for d in range(9):
        W['L0.v'][A0+d, 16*h+d] = 1.0
        W['L0.o'][16*h+d, S0+d] = 1.0
        W['L1.v'][C0+d, 16*h+d] = 1.0
        W['L1.o'][16*h+d, S1+9*h+d] = 1.0
# Eliminate candidates whose digit is assigned in any peer unit.
for d in range(9):
    j = d
    W['L0.up'][C0+d,j] = 1.0
    W['L0.up'][S0+d,j] = -18.0
    W['L0.up'][A0+d,j] = -2.0
    W['L0.down'][j,C0+d] = 1.0
    j = 9+d
    W['L0.up'][C0+d,j] = 1.0
    W['L0.down'][j,C0+d] = -1.0
    j = 18+d
    W['L0.up'][A0+d,j] = 1.0
    W['L0.down'][j,C0+d] = 1.0
    j = 27+d
    W['L0.up'][S0+d,j] = 1.0
    W['L0.down'][j,S0+d] = -1.0
# Propose naked singles and row, column, and box hidden singles.
for d in range(9):
    j = d
    W['L1.up'][A0+d,j] = 1.0
    W['L1.down'][j,P0+d] = 1.0
    j = 9+d
    for e in range(9):
        W['L1.up'][C0+e,j] = -1.0
    W['L1.up'][C0+d,j] += 2.0
    W['L1.b'][j] = -0.5
    W['L1.down'][j,P0+d] = 2.0
    for h in range(3):
        j = 18+9*h+d
        W['L1.up'][C0+d,j] = 2.0
        W['L1.up'][S1+9*h+d,j] = -9.0
        W['L1.b'][j] = -0.5
        W['L1.down'][j,P0+d] = 2.0
for j in range(27):
    W['L1.up'][S1+j,45+j] = 1.0
    W['L1.down'][45+j,S1+j] = -1.0
# Clamp proposals to a one-hot assignment and clear scratch.
for d in range(9):
    j = d
    W['L2.up'][P0+d,j] = 1.0
    W['L2.down'][j,A0+d] = 1.0
    W['L2.down'][j,P0+d] = -1.0
    j = 9+d
    W['L2.up'][P0+d,j] = 1.0
    W['L2.b'][j] = -1.0
    W['L2.down'][j,A0+d] = -1.0
    j = 18+d
    W['L2.up'][A0+d,j] = 1.0
    W['L2.down'][j,A0+d] = -1.0
for d in range(9):
    W['head'][A0+d,d] = 1.0
```
