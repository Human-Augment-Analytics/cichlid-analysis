### Iteration 1 — DT recovery from noisy action histories

Iteration 0 scored 0.7505 F1@50 and 0.8844 frame F1, with more predicted than annotated spans on five of six videos.
Five of 16 DT variants now pair corrupted histories with expert targets at return zero, the return used in live rollout.
The other variants retain their usual targets, and this run keeps the iteration 0 look-ahead and augmentation settings.
A causal proxy score at or below 0.7505 would refute the proposed improvement, and the benchmark bar is above 0.793.
