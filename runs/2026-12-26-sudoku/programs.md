# From zeros to a Sudoku solver

The first three layers extract candidates and identify contradictions. The final two layers implement Kimi’s choices, placement and rollback. Both programs run once to set the weights.

## WeightSmith scaffold

```python
# One token per cell. Pending writes are computed in channels 49 through 127.
W['emb'][1:, :9] = np.eye(9)
W['head'][:9, :] = np.eye(9)
for i in range(81):
    r, c = i//9, i%9
    W['pos'][i, 20] = 1
    W['pos'][i, 21] = i
    for h, u in enumerate([r, c, 3*(r//3)+c//3]):
        W['pos'][i,22+9*h+u] = 1

# Uniform attention within a row, column or box. A score gap of 256
# gives zero probability to unrelated cells in float32.
for layer in ['L0.', 'L1.']:
    for h in range(3):
        for d in range(9):
            j = 16*h+d
            for kind in ['q','k']:
                W[layer+kind][22+9*h+d, j] = 32
            W[layer+'v'][d,j] = 1
            if layer=='L0.':
                W[layer+'o'][j,49+d] = 9
            else:
                W[layer+'v'][59+d,j] = 1
                W[layer+'o'][j,68+9*h+d] = 9

# One uniform head broadcasts the number of live guesses.
W['L0.v'][9,48] = 1
W['L0.o'][48,58] = 81
for d in range(9):
    W['L0.b'][d] = 1
    W['L0.up'][:9,d] = -1
    W['L0.up'][49+d,d] = -2
    W['L0.up'][11+d,d] = -1
    W['L0.down'][d,59+d] = 1
    # An assignment sees its own digit three times. A fourth is a conflict.
    W['L0.up'][49+d,9+d] = 1
    W['L0.up'][d,9+d] = 30
    W['L0.b'][9+d] = -33.5
    W['L0.down'][9+d,95] = 1
# Multiple simultaneous forced digits in one cell also contradict.
W['L0.up'][:9,18] = 1
W['L0.b'][18] = -1
W['L0.down'][18,95] = 1
# Depth comparison has a margin to absorb small errors in the sum.
for j,b,k in [(19,1.5,1),(20,.5,-1)]:
    W['L0.up'][10,j] = 2
    W['L0.up'][58,j] = -2
    W['L0.b'][j] = b
    W['L0.down'][j,114] = k

# The only candidate in a blank, or the only place for this digit in any unit.
for d in range(9):
    W['L1.up'][59:68,d] = -1
    W['L1.up'][59+d,d] += 2
    W['L1.down'][d,96+d] = 1
    # Choose the smallest remaining digit in each cell for possible branching.
    W['L1.up'][59+d,9+d] = 1
    W['L1.up'][59:59+d,9+d] = -1
    W['L1.down'][9+d,105+d] = 1
    for h in range(3):
        u = 9*h+d
        for j,k,b in [(18+2*u,1,3.5),(19+2*u,-1,2.5)]:
            W['L1.up'][68+u,j] = -2
            W['L1.up'][59+d,j] = 4
            W['L1.b'][j] = b-4
            W['L1.down'][j,96+d] = k
        W['L1.up'][68+u,72+u] = -2
        W['L1.b'][72+u] = 1
        W['L1.down'][72+u,95] = 1
# A blank with no available digit.
W['L1.up'][:9,99] = -1
W['L1.up'][59:68,99] = -1
W['L1.b'][99] = 1
W['L1.down'][99,95] = 1

# Pick one blank with the fewest candidates, then the lowest index.
W['L2.q'][20,0] = 4
W['L2.k'][:9,0] = -128000
W['L2.k'][59:68,0] = -12800
W['L2.k'][21,0] = -128
W['L2.v'][21,0] = 1
W['L2.o'][0,115] = 1
# Broadcast conflicts, forced moves and pending retries.
W['L2.v'][95,16] = 1
W['L2.v'][96:105,17] = 1
W['L2.v'][11,18] = 1
for h in range(3):
    W['L2.o'][16+h,116+h] = 81
for j,k in [(0,1),(1,-1)]:
    W['L2.up'][21,j] = k
    W['L2.up'][115,j] = -k
    W['L2.down'][j,119] = 1
for j in range(3):
    W['L2.up'][116+j,2+j] = -4
    W['L2.b'][2+j] = 1
    W['L2.down'][2+j,120+j] = 1
W['L2.up'][96:105,5] = -1
W['L2.b'][5] = 1
W['L2.down'][5,123] = 1
W['L2.up'][58,6] = -2
W['L2.b'][6] = 1
W['L2.down'][6,124] = 1
for d in range(9):
    W['L2.up'][96+d,8+d] = 1
    W['L2.b'][8+d] = -1
    W['L2.down'][8+d,96+d] = -1
```

## Kimi’s selected program

```python
# L3: exact global control bits in the three free scratch channels.
# 125 = undo, 126 = valid pending retry, 127 = ordinary single guess.
W['L3.up'][120, 0] = -1.0
W['L3.b'][0] = 1.0
W['L3.down'][0, 125] = 1.0
W['L3.up'][120, 1] = 1.0
W['L3.up'][122, 1] = -1.0
W['L3.down'][1, 126] = 1.0
W['L3.up'][120, 2] = 1.0
W['L3.up'][122, 2] = 1.0
W['L3.up'][121, 2] = 1.0
W['L3.b'][2] = -2.0
W['L3.down'][2, 127] = 1.0

n = [0]
C = 100.0

def neuron(terms, bias, outputs):
    i = n[0]
    n[0] += 1
    for c, v in terms:
        W['L4.up'][c, i] = v
    W['L4.b'][i] = bias
    for c, v in outputs:
        W['L4.down'][i, c] = v

# Undo every digit at the latest nonzero decision depth.
for d in range(9):
    neuron([(d, 1.0), (125, 1.0), (114, 1.0), (124, -1.0)], -2.0,
           [(d, -1.0)])

# Retry has priority: install its lowest currently legal digit.
for d in range(9):
    neuron([(105 + d, 1.0), (126, 1.0), (11, 1.0)], -2.0,
           [(d, 1.0)])

# Ordinary branch: install M only at the zero-distance blank winner.
for d in range(9):
    neuron([(105 + d, 1.0), (127, 1.0), (119, -1.0)], -1.0,
           [(d, 1.0)])

# Simultaneous naked/hidden forced assignments.
for d in range(9):
    neuron([(96 + d, 1.0), (120, 1.0), (122, 1.0), (121, -1.0)], -2.0,
           [(d, 1.0)])

# Remove the old guessed bit on rollback.
neuron([(9, 1.0), (125, 1.0), (114, 1.0), (124, -1.0)], -2.0,
       [(9, -1.0)])

# Mark exactly the retried cell or the ordinary branch winner as guessed.
neuron([(105, 1.0), (106, 1.0), (107, 1.0), (108, 1.0), (109, 1.0),
        (110, 1.0), (111, 1.0), (112, 1.0), (113, 1.0),
        (126, 1.0), (11, 1.0)], -2.0, [(9, 1.0)])
neuron([(105, 1.0), (106, 1.0), (107, 1.0), (108, 1.0), (109, 1.0),
        (110, 1.0), (111, 1.0), (112, 1.0), (113, 1.0),
        (127, 1.0), (119, -1.0)], -1.0, [(9, 1.0)])

# Clear timestamps of all undone cells, using a large conditional offset.
neuron([(10, 1.0), (125, C), (114, C), (124, -C)], -2.0 * C,
       [(10, -1.0)])

# Forced moves receive timestamp D; guesses receive D+1 directly.
neuron([(58, 1.0), (120, C), (122, C), (121, -C), (123, -C)],
       -2.0 * C, [(10, 1.0)])
neuron([(58, 1.0), (105, C), (106, C), (107, C), (108, C), (109, C),
        (110, C), (111, C), (112, C), (113, C), (126, C), (11, C)],
       1.0 - 3.0 * C, [(10, 1.0)])
neuron([(58, 1.0), (105, C), (106, C), (107, C), (108, C), (109, C),
        (110, C), (111, C), (112, C), (113, C), (127, C), (119, -C)],
       1.0 - 2.0 * C, [(10, 1.0)])

# Clear every old ban on rollback, and clear the consumed ban on retry.
for d in range(9):
    neuron([(11 + d, 1.0), (125, 1.0), (126, 1.0)], -1.0,
           [(11 + d, -1.0)])

# At the undone guessed cell, install precisely the prefix through its digit.
for d in range(9):
    outs = []
    for j in range(d + 1):
        outs.append((11 + j, 1.0))
    neuron([(d, 1.0), (9, 1.0), (125, 1.0), (114, 1.0), (124, -1.0)],
           -3.0, outs)

# Subtract every nonnegative scratch feature, including L3's control bits.
for c in range(49, 128):
    neuron([(c, 1.0)], 0.0, [(c, -1.0)])
```
