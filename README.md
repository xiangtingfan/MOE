# EEG Sample-level Graph-Temporal GMoE

Input sample shape: `[B, T, 5, 62]`.

Windowing:

- `time_window`: number of frames per sample window.
- `overlap`: number of overlapping frames between adjacent windows. Effective `stride = time_window - overlap`.
- `stride`: legacy direct stride setting. If `overlap` is set, `overlap` takes precedence.

Model structure:

1. reshape `[B,T,5,62] -> [B,T,310]`
2. add CLS and positional embedding: `[B,T+1,310]`
3. node band embedding: `[B,T+1,62,5] -> [B,T+1,62,H]`
4. flatten node features: `[B,T+1,62H]`
5. `num_layers-1` shared graph-causal temporal blocks
6. final sample-level cosine top-k MoE graph-causal temporal expert layer
7. CLS classifier

Run one target:

```bash
python run_loso.py --config configs/seed.yaml --target_subject 0
```

Run full LOSO:

```bash
python run_loso.py --config configs/seed.yaml --target_subject -1
```
