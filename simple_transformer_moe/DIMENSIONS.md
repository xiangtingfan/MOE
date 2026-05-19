# Simple Transformer MoE Dimension Trace

This branch keeps the original sample-level MoE idea, but removes GNN experts and removes the CLS token.

Notation:

```text
B = batch size
T = time_window
C = EEG channels = 62
V = frequency bands = 5
D_in = C * V = 310
D = model hidden dim
E = number of experts
K = top-k experts
M = classifier hidden dim
Y = number of classes
```

For SEED:

```text
Y = 3
```

For SEED-IV:

```text
Y = 4
```

## 1. DataLoader Output

The dataset interface stays unchanged:

```text
x:          [B, T, V, C]
y:          [B]
subject_id: [B]
trial_id:   [B]
```

Current default window:

```text
x: [B, 5, 5, 62]
```

## 2. Tokenization Without CLS

No CLS token is added.

We only flatten band and channel dimensions for each time step:

```text
[B, T, V, C]
-> permute/reshape
[B, T, C * V]
```

So:

```text
[B, 5, 5, 62] -> [B, 5, 310]
```

Each time step is one token.

## 3. Input Projection

Project each token from raw DE feature space to model hidden space:

```text
Linear(D_in, D)
```

Shape:

```text
[B, T, 310] -> [B, T, D]
```

Example if `D=128`:

```text
[B, 5, 310] -> [B, 5, 128]
```

## 4. Positional Embedding

Because there is no CLS, positional embedding length is exactly `T`:

```text
pos_embedding: [1, T, D]
```

After addition:

```text
[B, T, D] + [1, T, D] -> [B, T, D]
```

## 5. Shared Transformer Blocks

Each shared block is a standard Transformer encoder-style block:

```text
LayerNorm
Multi-head self-attention over T tokens
Residual
LayerNorm
FFN
Residual
```

Shape is unchanged:

```text
[B, T, D] -> [B, T, D]
```

There is no graph adjacency and no channel graph convolution.

## 6. Router Input

Because there is no CLS, the router cannot use `h[:, 0]`.

Use mean pooling over time tokens:

```text
z_router = mean(h, dim=1)
```

Shape:

```text
h:        [B, T, D]
z_router: [B, D]
```

Example:

```text
[B, 5, 128] -> [B, 128]
```

## 7. Router Output

Cosine top-k router can stay conceptually unchanged:

```text
z_router: [B, D]
expert_keys: [E, D]
```

Output:

```text
gates:    [B, E]
topk_idx: [B, K]
```

Example if `E=4`, `K=2`:

```text
gates:    [B, 4]
topk_idx: [B, 2]
```

## 8. Expert Network

Each expert is a lightweight Transformer/FFN expert over the token sequence.

Simple FFN expert:

```text
LayerNorm(D)
Linear(D, D_ff)
GELU
Dropout
Linear(D_ff, D)
Dropout
Residual
```

Shape per expert:

```text
[B, T, D] -> [B, T, D]
```

Stack all experts:

```text
expert_outs: [B, E, T, D]
```

Weighted sum:

```text
gates[:, :, None, None] * expert_outs
-> [B, E, T, D]
sum over E
-> [B, T, D]
```

## 9. MoE Residual

Keep the existing residual-scale idea:

```text
x_moe = x + moe_residual_scale * (x_moe - x)
```

Shape:

```text
[B, T, D] -> [B, T, D]
```

## 10. Final Pooling

Since there is no CLS, final sample representation uses mean pooling:

```text
pooled = mean(h, dim=1)
```

Shape:

```text
[B, T, D] -> [B, D]
```

Example:

```text
[B, 5, 128] -> [B, 128]
```

## 11. Classifier

Use a small projection head:

```text
LayerNorm(D)
Linear(D, M)
GELU
Dropout
LayerNorm(M)
Linear(M, Y)
```

Shape:

```text
[B, D] -> [B, M] -> [B, Y]
```

Example SEED with `D=128`, `M=64`, `Y=3`:

```text
[B, 128] -> [B, 64] -> [B, 3]
```

Example SEED-IV with `D=128`, `M=64`, `Y=4`:

```text
[B, 128] -> [B, 64] -> [B, 4]
```

## Full Path Example

With:

```text
T = 5
C = 62
V = 5
D = 128
E = 4
K = 2
M = 64
```

SEED path:

```text
DataLoader:
[B, 5, 5, 62]

Flatten time tokens:
[B, 5, 310]

Input projection:
[B, 5, 128]

Shared Transformer blocks:
[B, 5, 128]

Router:
mean over T -> [B, 128]
router -> gates [B, 4], topk_idx [B, 2]

Experts:
4 experts each: [B, 5, 128] -> [B, 5, 128]
stack: [B, 4, 5, 128]
weighted sum: [B, 5, 128]

Final pooling:
mean over T -> [B, 128]

Classifier:
[B, 128] -> [B, 64] -> [B, 3]
```

