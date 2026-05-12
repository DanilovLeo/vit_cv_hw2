# HW2: Simple CNN vs ViT-Tiny Linear Probe

Compare a from-scratch 3-block CNN with a frozen ViT-Tiny linear probe on Imagenette.
Covers a full PyTorch training loop, TensorBoard logging, `torch.profiler` traces, and validation metrics.

---

## Install dependencies

```bash
pip install -r requirements.txt
```

> Tested with Python 3.9 / PyTorch 2.0.

---

## Run the notebook

```bash
jupyter notebook hw2.ipynb
# or
jupyter nbconvert --to notebook --execute --inplace hw2.ipynb
```

The notebook auto-detects the device. On CPU it uses 20 % of the data and 3 epochs so runtime stays reasonable (≈ 15–30 min).

---

## Dataset

Imagenette 160 px (fastai, 10 classes) is downloaded automatically to `./data/`.
If the download fails, the notebook falls back to the first 5 classes of CIFAR-10, also saved under `./data/`.

---

## Artifacts produced

| Path | Description |
|------|-------------|
| `runs/cnn/` | TensorBoard logs — SimpleCNN (loss, accuracy, LR, weight/grad histograms) |
| `runs/vit_probe/` | TensorBoard logs — ViT-Tiny linear probe |
| `traces/cnn_trace.json` | Chrome trace — SimpleCNN (50 profiler steps) |
| `traces/vit_trace.json` | Chrome trace — ViT-Tiny (50 profiler steps) |
| `best_cnn.pth` | Best SimpleCNN checkpoint (by val accuracy) |
| `best_vit_probe.pth` | Best ViT-Tiny checkpoint |
| `cnn_cm.png` | Confusion matrix — SimpleCNN |
| `vit_cm.png` | Confusion matrix — ViT-Tiny linear probe |

Launch TensorBoard:
```bash
tensorboard --logdir runs/
```

Inspect profiler traces in Chrome at `chrome://tracing` (load the `.json` files).

---

## Results summary

| Model | Val Accuracy | Macro-F1 |
|-------|-------------|---------|
| SimpleCNN | 0.6082 | 0.5989 |
| ViT-Tiny LP | **0.9315** | **0.9314** |

*Trained on Imagenette (full dataset, 8 epochs, T4 GPU).*

---

## Conclusions

- **Convergence speed:** ViT-Tiny linear probe converges much faster — already 80 % train accuracy in epoch 1 vs 35 % for the CNN. The pretrained backbone extracts rich features immediately; the CNN must learn them from scratch over all 8 epochs.

- **Generalisation:** ViT-Tiny linear probe achieves 93.15 % val accuracy and 0.9314 macro-F1; the CNN reaches 60.82 % and 0.5989. The gap is large even though only 1 930 parameters are trained for ViT vs 94 986 for the CNN.

- **Profiler — CNN:** On the CPU side the dominant cost is `DataLoader` prefetching and `cudaStreamSynchronize` (host–device transfer). On the GPU side `aten::cudnn_convolution` kernels dominate CUDA time — expected for a conv-heavy model with small feature maps.

- **Profiler — ViT-Tiny:** `aten::addmm` (linear projections inside attention and MLP blocks) accounts for over 50 % of CUDA time, with `aten::scaled_dot_product_attention` and `aten::layer_norm` also prominent. The ViT issues roughly twice as many CUDA kernel launches per step (7 100 vs 3 800), reflecting its deeper, more parallel compute graph.

- **Honest limitation:** A linear probe is not a fair fight — the ViT backbone was pretrained on ImageNet, which already contains all Imagenette classes. Fine-tuning the full ViT or training the CNN for more epochs with a scheduler would give a more balanced comparison.
