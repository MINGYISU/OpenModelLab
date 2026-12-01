# flickr8k-qwen3vl-2b: image-text embeddings

## jxie_flickr8k-test

| Run | model | attn | lora | vision | batch | gradcache | warmup | steps | lr | pooling | temp | Seeds | i2t R@1 | i2t R@5 | i2t R@10 | t2i R@1 | t2i R@5 | t2i R@10 | RSUM | ΔRSUM | Peak mem (GB) | Samples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zero-shot | - | - | - | - | - | - | - | - | - | - | - | - | 0.1 | 0.6 | 1.2 | 0.1 | 0.5 | 1.0 | 3.5 | -557.5 | - | - |
| base | Qwen3-VL-2B-Instruct | sdpa | r16/α32 | frozen | 64 | no | 5% | 400 | 0.0001 | last | 0.02 | 42,43 | **89.2 ± 1.0** | **98.9 ± 0.1** | **99.9 ± 0.1** | **79.2 ± 0.1** | **95.6 ± 0.3** | **98.3 ± 0.2** | **561.0 ± 0.3** | +0.0 | 11.3 | 5.9 |

Recalls and RSUM are in percent; mean ± std over seeds when a config has several. Best per column in bold. Batch is the effective (global) batch size. Peak mem and samples/s come from run.json (samples/s includes in-training eval).
