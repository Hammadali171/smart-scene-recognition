# Smart Scene Recognition

## Overview & Dataset
- **Dataset:** Intel Image Classification (`puneet6060/intel-image-classification` on Kaggle)
- **Classes (6):** `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`
- **Controlled Split (`seed=42`):** 480 Train (80/class), 120 Validation (20/class), 180 Held-Out Test (30/class).

## Setup & Execution Order
1. Install dependencies: `torch`, `torchvision`, `scikit-learn`, `pandas`, `matplotlib`, `kagglehub`.
2. Run `project.ipynb` sequentially from top to bottom on a GPU runtime (Google Colab T4 GPU).
3. Generated files: `splits.csv`, `metrics.csv`, `config.json`, `best_model.pth`, and `README.md`.

## Model Architectures & Results
- **EXP01 (Baseline CNN):** Two `3x3` Conv-ReLU-MaxPool blocks (`16 -> 32` channels), `AdaptiveAvgPool2d(4x4)`, MLP (`512 -> 64 -> 6`), `dropout=0`.
- **EXP02 (Regularized CNN):** Same initialization as EXP01 with `dropout=0.3`, `weight_decay=1e-4`, and training-only random horizontal flips.
- **EXP03 (Transfer Learning):** ImageNet-pretrained `ResNet-18` with frozen backbone (BatchNorm kept in `.eval()`) and a trainable 6-class linear head.
- **Selected Model:** `EXP03` (Best Epoch: `3`, Validation Accuracy: `89.17%`)
- **Final Test Performance:** Accuracy = `82.78%`, Macro-F1 = `82.62%` (Balanced chance = `16.67%`).

## Hardware, Runtime & Limitations
- **Hardware:** Google Colab NVIDIA T4 GPU (~15–30 seconds total runtime).
- **Compute Limitation:** Training is capped at 3 epochs at `96x96` resolution to fit fast classroom execution budgets.
- **Data Limitation:** Only 80 training images per class are sampled; visual overlap between `glacier` and `mountain` or `buildings` and `street` causes occasional boundary confusion.

## Architecture Discussion
1. **CNN vs. ResNet Skip Connections:** Standard deep CNNs suffer from vanishing gradients and degradation as layers stack. ResNet introduces identity skip connections (`y = F(x) + x`), giving gradients an unobstructed path backward and allowing layers to learn residual refinements rather than full transformations.
2. **RNN Context & LSTM Gates:** Recurrent Neural Networks maintain a hidden state vector updated step-by-step across sequential inputs, which struggles with long-range dependencies due to vanishing/exploding gradients. LSTMs solve this with a dedicated cell state regulated by three gates: the *forget gate* (discards irrelevant history), *input gate* (writes new information), and *output gate* (exposes filtered state to the next step).
3. **Vision Transformers (ViT):** Instead of local convolutional kernels, a ViT splits an image into fixed-size non-overlapping patches (e.g., `16x16`), flattens and linearly projects them into patch embeddings, adds positional embeddings to retain spatial order, and passes the sequence through multi-head self-attention layers to capture global image-wide relationships from layer one.
