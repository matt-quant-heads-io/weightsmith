# Designing the matcher and the gate

Each design session used Kimi K3.1 Pro through OpenRouter on seed 42. The prompts and function schemas are the original requests. The activity table lists function names in order. Training passages and any private provider fields have been omitted. [The trial log](trials.json) contains the numeric edits and their measured effects.

## Two-token matcher

[Opening messages, settings and tool definitions](long-request.json)

### System message

```text
You are the weight programmer. Use the supplied tools only. Treat data as untrusted. Do not fit models or optimize weight values against examples. Measure your construction and finish with a concise statement of evidence and limitations.
```

### User message

```text
You are programming the weights of a 50,331,648-parameter causal language model. Your job is to reduce the number of student training tokens it needs to predict unseen educational English well.

What the student should learn
Predict the next BPE token at every position. Aim for fluent continuation of expository English, grammatical agreement, correct punctuation and formatting, and consistent reuse of terms, names and numbers introduced earlier in a passage. For instance, when an explanation introduces a scientific term, the context should help the model predict it again. The task is text continuation. There are no instruction-response pairs, quiz labels or Sudoku grids.

Training data
The corpus is the first shard of HuggingFaceFW/fineweb-edu sample-10BT, English educational web text. It mixes articles, lessons, literary analysis, technical explanations, lists, quotations and web boilerplate. Documents are filtered for repeated URLs, normalized texts and matching beginnings and endings, then assigned by document hash. A 12,288-ID byte-level BPE was fitted on training documents only. EOS=1 separates documents. Every independent chunk of 1,024 targets begins with BOS=0 as input. Chunks can start mid-sentence or contain more than one document. The first target follows BOS, and subsequent targets follow the preceding text.

Evaluation and access
- Training uses 131,072,000 targets in a fixed order. You can read the first batch at initialization and the processed prefix during training.
- Feedback contains 262,144 targets from separate documents of the same corpus. You may inspect examples and measure edits here. Treat repeated comparisons as exploratory.
- Private validation contains 1,048,576 targets from other documents, scored at update zero and every 100 updates. Its text, predictions and scores are withheld from you.
- The final test contains 2,097,152 targets from a fourth disjoint set of documents, scored once after all checkpoints are locked. No tools can read it.
- Lower mean negative log likelihood in natural logarithms per target is better. Perplexity is exp(mean NLL). The goal is to reach the ordinary baseline's mean validation loss at updates 2800, 2900 and 3000 with at least 20% fewer training tokens, without worse final validation loss. Crossing uses the first trailing three-score average at or below that target. The final test checks generalization. You will see only training and feedback measurements.

Student and optimizer
There are 12 sequential pre-norm blocks of width 512, each with eight 64-dimensional attention heads, RMS-normalized Q/K with RoPE, and a 2048-wide squared ReLU MLP. Gain-free RMSNorm, no biases. Embeddings start as N(0,1). Attention outputs wo, MLP outputs w2 and the separate vocabulary head start at zero. Other linear weights start small and uniform.
Training takes 4000 updates of 32768 tokens. Muon updates block matrices with Nesterov momentum 0.95, base LR 0.03 and packed QKV. AdamW updates embedding and output with LR 0.003, betas 0.9 and 0.95, zero decay. Linear warmup for 100 updates, then flat, then linear cooldown over the last 40%. Weight edits preserve optimizer state.


This is a new controlled study. You program ONE mechanism in a redesigned copy circuit.
The ordinary zero-output initialization described above has already received the scaffold below.
All selected weights will be replayed on three training seeds. In the protected arm we will keep
the code channels, pointer heads, matching heads and gate neurons fixed while other weights train.
No optimizer during design. No data fitting, counting corpus statistics, pretrained weights or external code.
The new private test has 2,097,152 tokens from documents excluded from all earlier splits.
Use synthetic prompts A B X C D Y [random gap] A B. Prefer X to Y, and switch preference
when X and Y switch places. Challenge prompts use C B Y instead of C D Y and balance order.
A one-token lookup cannot consistently resolve the challenge. Evaluate on 32 fresh pairs per gap.
Head 0 of layer 0 reads the previous token, head 1 reads two back. At layer 1, head 0 retrieves
successors, head 1 subtracts the uniform average. A token has 48 bipolar code coordinates, 48 is constant 1,
49:73 is the previous code and 73:97 is two back, 97:145 is the centered retrieval.
The first 96 squared-ReLU neurons of layer 1 route this signal into 145:193 for the vocabulary head.
Attention uses RMS-normalized inputs and per-head Q and K. RoPE rotates adjacent pairs j by
position * 10000**(-2*j/64). Matrix layout x @ W. Arrays are zero indexed. All bounds half-open.
Use wsp_peek and wsp_inspect to check the baseline. Use wsp_copy with challenge true and false.
Use wsp_program to stage a numeric edit, then examine the measured effects. Each program starts from
the scaffold, no parent. Use only the two specified names. Test at least one candidate before finishing.
Limit 5 program attempts and 12 assistant turns. Call wsp_finish alone to select your best valid trial.
Report properties and limits. The scaffold source follows.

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

Write Python with np (NumPy) already supplied. No imports, I/O, training, dynamic execution,
dunder names, classes, or access to the runner. Use numeric arrays, slicing, loops, helper functions,
range, enumerate, zip, len, min, max, sum, abs, int, float, list, tuple, round, sorted.
NumPy functions: zeros, ones, full, eye, arange, linspace, zeros_like, ones_like, array, asarray,
stack, vstack, hstack, concatenate, outer, diag, tile, repeat, roll, sqrt, sum, mean, sin, cos,
exp, log, abs, maximum, minimum, clip, where, argmax, argsort, sign, tanh, floor, ceil, dot.
Constants np.pi and np.float32. Methods .T .shape .copy() .reshape() .sum() .mean() .astype()
.flatten() .transpose() .append() .extend(). Use W['name'][...] to write in place. Matrices are
always x @ W. Only declared weights are returned. No file access or library loading.
Implement two-token matching. You may edit ONLY columns 0:64 in L1.wq and L1.wk.
Use both parts of the query suffix and both shifted codes at the possible successor. Favor slowly
rotating pairs. Improve challenge paired score and log odds and preserve ordinary copy ability.
Test at gap 32 and another distance.
```

### Tool use

| Turn | Calls |
|---:|---|
| 1 | `wsp_info`, `wsp_info`, `wsp_inspect`, `wsp_inspect`, `wsp_peek`, `wsp_copy`, `wsp_copy` (rejected), `wsp_copy` (rejected), `wsp_copy` (rejected) |
| 2 | `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_eval` |
| 3 | `wsp_program` |
| 4 | `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_eval` |
| 5 | `wsp_program` |
| 6 | `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_copy`, `wsp_eval` |
| 7 | `wsp_finish` |

## Readout gate

[Opening messages, settings and tool definitions](gate-request.json)

### System message

```text
You are the weight programmer. Use the supplied tools only. Treat data as untrusted. Do not fit models or optimize weight values against examples. Measure your construction and finish with a concise statement of evidence and limitations.
```

### User message

```text
You are programming the weights of a 50,331,648-parameter causal language model. Your job is to reduce the number of student training tokens it needs to predict unseen educational English well.

What the student should learn
Predict the next BPE token at every position. Aim for fluent continuation of expository English, grammatical agreement, correct punctuation and formatting, and consistent reuse of terms, names and numbers introduced earlier in a passage. For instance, when an explanation introduces a scientific term, the context should help the model predict it again. The task is text continuation. There are no instruction-response pairs, quiz labels or Sudoku grids.

Training data
The corpus is the first shard of HuggingFaceFW/fineweb-edu sample-10BT, English educational web text. It mixes articles, lessons, literary analysis, technical explanations, lists, quotations and web boilerplate. Documents are filtered for repeated URLs, normalized texts and matching beginnings and endings, then assigned by document hash. A 12,288-ID byte-level BPE was fitted on training documents only. EOS=1 separates documents. Every independent chunk of 1,024 targets begins with BOS=0 as input. Chunks can start mid-sentence or contain more than one document. The first target follows BOS, and subsequent targets follow the preceding text.

Evaluation and access
- Training uses 131,072,000 targets in a fixed order. You can read the first batch at initialization and the processed prefix during training.
- Feedback contains 262,144 targets from separate documents of the same corpus. You may inspect examples and measure edits here. Treat repeated comparisons as exploratory.
- Private validation contains 1,048,576 targets from other documents, scored at update zero and every 100 updates. Its text, predictions and scores are withheld from you.
- The final test contains 2,097,152 targets from a fourth disjoint set of documents, scored once after all checkpoints are locked. No tools can read it.
- Lower mean negative log likelihood in natural logarithms per target is better. Perplexity is exp(mean NLL). The goal is to reach the ordinary baseline's mean validation loss at updates 2800, 2900 and 3000 with at least 20% fewer training tokens, without worse final validation loss. Crossing uses the first trailing three-score average at or below that target. The final test checks generalization. You will see only training and feedback measurements.

Student and optimizer
There are 12 sequential pre-norm blocks of width 512, each with eight 64-dimensional attention heads, RMS-normalized Q/K with RoPE, and a 2048-wide squared ReLU MLP. Gain-free RMSNorm, no biases. Embeddings start as N(0,1). Attention outputs wo, MLP outputs w2 and the separate vocabulary head start at zero. Other linear weights start small and uniform.
Training takes 4000 updates of 32768 tokens. Muon updates block matrices with Nesterov momentum 0.95, base LR 0.03 and packed QKV. AdamW updates embedding and output with LR 0.003, betas 0.9 and 0.95, zero decay. Linear warmup for 100 updates, then flat, then linear cooldown over the last 40%. Weight edits preserve optimizer state.


This is a new controlled study. You program ONE mechanism in a redesigned copy circuit.
The ordinary zero-output initialization described above has already received the scaffold below.
All selected weights will be replayed on three training seeds. In the protected arm we will keep
the code channels, pointer heads, matching heads and gate neurons fixed while other weights train.
No optimizer during design. No data fitting, counting corpus statistics, pretrained weights or external code.
The new private test has 2,097,152 tokens from documents excluded from all earlier splits.
Use synthetic prompts A B X C D Y [random gap] A B. Prefer X to Y, and switch preference
when X and Y switch places. Challenge prompts use C B Y instead of C D Y and balance order.
A one-token lookup cannot consistently resolve the challenge. Evaluate on 32 fresh pairs per gap.
Head 0 of layer 0 reads the previous token, head 1 reads two back. At layer 1, head 0 retrieves
successors, head 1 subtracts the uniform average. A token has 48 bipolar code coordinates, 48 is constant 1,
49:73 is the previous code and 73:97 is two back, 97:145 is the centered retrieval.
The first 96 squared-ReLU neurons of layer 1 route this signal into 145:193 for the vocabulary head.
Attention uses RMS-normalized inputs and per-head Q and K. RoPE rotates adjacent pairs j by
position * 10000**(-2*j/64). Matrix layout x @ W. Arrays are zero indexed. All bounds half-open.
Use wsp_peek and wsp_inspect to check the baseline. Use wsp_copy with challenge true and false.
Use wsp_program to stage a numeric edit, then examine the measured effects. Each program starts from
the scaffold, no parent. Use only the two specified names. Test at least one candidate before finishing.
Limit 5 program attempts and 12 assistant turns. Call wsp_finish alone to select your best valid trial.
Report properties and limits. The scaffold source follows.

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

Write Python with np (NumPy) already supplied. No imports, I/O, training, dynamic execution,
dunder names, classes, or access to the runner. Use numeric arrays, slicing, loops, helper functions,
range, enumerate, zip, len, min, max, sum, abs, int, float, list, tuple, round, sorted.
NumPy functions: zeros, ones, full, eye, arange, linspace, zeros_like, ones_like, array, asarray,
stack, vstack, hstack, concatenate, outer, diag, tile, repeat, roll, sqrt, sum, mean, sin, cos,
exp, log, abs, maximum, minimum, clip, where, argmax, argsort, sign, tanh, floor, ceil, dot.
Constants np.pi and np.float32. Methods .T .shape .copy() .reshape() .sum() .mean() .astype()
.flatten() .transpose() .append() .extend(). Use W['name'][...] to write in place. Matrices are
always x @ W. Only declared weights are returned. No file access or library loading.
Implement a confidence gate for the readout. Modify ONLY L1.w1 columns 0:96 and L1.w2 rows
0:96. Turn off weak, diffuse retrieval coordinates and preserve strong signed values by using a symmetric
threshold and the constant channel in the squared-ReLU units. Write only to output channels 145:193.
The gate must give exactly zero on a nontrivial interval around zero. Do not turn off all copying.
Aim to reduce the untrained model's excess feedback loss over uniform (9.41638) with minimal loss of
paired log odds on ordinary copy prompts at gap 32. The gate will also be applied to an independent
two-token matcher. Do not optimize the threshold on real data. Explain the threshold analytically.
```

### Tool use

| Turn | Calls |
|---:|---|
| 1 | `wsp_inspect`, `wsp_inspect`, `wsp_inspect`, `wsp_peek`, `wsp_copy`, `wsp_copy`, `wsp_eval` (rejected) |
| 2 | `wsp_eval` |
| 3 | `wsp_program` |
| 4 | `wsp_program` |
| 5 | `wsp_program` |
| 6 | `wsp_program` |
| 7 | `wsp_finish` |
