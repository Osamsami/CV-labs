# Lab Assignment 04

## Vision Transformer (ViT) vs. CNN

**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

Deep Learning & Computer Vision Laboratory | Practical & Analytical Assignment

| | |
|---|---|
| **Name** | Osam Sami |
| **Registration No** | FA23-BAI-056 |
| **Course** | Computer Vision (Semester 7), COMSATS University Islamabad, Wah Campus |
| **Personalization digits** | d1 = 5, d2 = 6 |
| **Random seed** | (d1 x 10) + d2 = **56** |

---

## Objective

Implement a Convolutional Neural Network (CNN) and a Vision Transformer (ViT) on a small image classification task, then check how both behave when the spatial structure of the test images is destroyed by shuffling image blocks. The lab also covers a handwritten attention trace (Part 2) and conceptual viva questions (Part 3).

## Folder Contents

```
Lab12/ViT-vs-CNN/
├── ViT_vs_CNN.ipynb
├── README.md
├── Lab_assignment-04(Q-A).pdf
└── assets/
    ├── fig1_original_vs_shuffled.png
    ├── fig2_training_curves.png
    ├── fig3_accuracy_comparison.png
    ├── fig4_cls_attention_maps.png
    ├── results_table.csv / results_table.md
    ├── multi_shuffle_runs.csv / multi_shuffle_summary.csv
    ├── ablation_positional_embedding.csv
    ├── quadratic_scaling.csv
    └── results.json
```

The notebook was run in Google Colab on a T4 GPU.

---

# Part 1: Coding & Empirical Comparison

## Setup

| Item | Value |
|---|---|
| Dataset | CIFAR-10, 4-class subset: Airplane, Automobile, Bird, Cat |
| Training images | 2,000 (500 per class) |
| Test images | 500 (125 per class) |
| Random seed | 56 (used for subset selection, weight init, data order and shuffling) |
| Epochs | 10 |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4, batch size 64 |
| Augmentation | None |
| Normalization | Per-channel mean and std of the training subset |

### Model A: Standard CNN
Three blocks of `Conv2D (3x3) -> ReLU -> MaxPool (2x2)` with 32, 64 and 128 channels, followed by a linear classification head on the flattened 128 x 4 x 4 feature map.

### Model B: Mini-ViT
32 x 32 input split into non-overlapping 4 x 4 patches (8 x 8 = 64 patches), linear patch embedding with D = 32, learnable [CLS] token, learnable positional embedding (65 x 32), 2 Transformer encoder blocks with 2 attention heads each (MLP hidden size 64), then a linear head on the [CLS] output.

### Corrupted Test Set
Each test image is divided into a 4 x 4 grid (16 blocks of 8 x 8 pixels) and the 16 blocks are randomly permuted, independently per image.

![Original vs shuffled](assets/fig1_original_vs_shuffled.png)

## Required Results Table

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 3.26 s | 2.39 s |
| Accuracy on Original Test Set (%) | 74.20 | 66.00 |
| Accuracy on Patch-Shuffled Test Set (%) | 46.80 | 64.60 |
| Accuracy Drop (Delta %) | 27.40 | 1.40 |

![Accuracy comparison](assets/fig3_accuracy_comparison.png)

Chance level for 4 classes is 25%.

## Training Curves

![Training curves](assets/fig2_training_curves.png)

Final training accuracy was 87.0% for the CNN and 72.9% for the Mini-ViT. The CNN reached a higher test accuracy and learned faster, which matches the small-data behaviour discussed in Part 3.

## Robustness Over Multiple Shuffles

The main table uses the shuffle generated with seed 56. To check that this is not a lucky shuffle, the test set was shuffled 5 times (seeds 56 to 60) with the same trained models.

| Shuffle Seed | CNN Accuracy (%) | Mini-ViT Accuracy (%) |
|---|---|---|
| 56 | 46.8 | 64.6 |
| 57 | 51.4 | 63.0 |
| 58 | 48.2 | 63.2 |
| 59 | 46.6 | 62.2 |
| 60 | 45.0 | 61.4 |

| Model | Original (%) | Shuffled Mean (%) | Shuffled Std (%) | Mean Drop (%) |
|---|---|---|---|---|
| CNN | 74.2 | 47.6 | 2.15 | 26.6 |
| Mini-ViT | 66.0 | 62.88 | 1.07 | 3.12 |

The gap between the two models is consistent across all 5 shuffles. Note that the models themselves were trained once (seed 56), so this checks the variation due to the shuffle only, not due to training.

## Self-Attention Dynamics: [CLS] Attention Maps

Attention of the [CLS] token over the 8 x 8 patch grid (last encoder block, averaged over both heads), shown for original and shuffled images.

![CLS attention maps](assets/fig4_cls_attention_maps.png)

In the shuffled images, the [CLS] token still puts most of its attention on the patches that contain the cat (fur, ears, body), wherever those blocks ended up. The attention follows patch content, not patch position.

## Ablation: ViT Without Positional Embeddings (Epos = 0)

| Model | Original (%) | Shuffled (%) | Drop (%) |
|---|---|---|---|
| CNN | 74.2 | 46.8 | 27.4 |
| Mini-ViT (with Epos) | 66.0 | 64.6 | 1.4 |
| Mini-ViT (Epos = 0) | 59.4 | 59.4 | 0.0 |

With Epos = 0 the accuracy is exactly the same on original and shuffled images. This is expected, since shuffling 8 x 8 blocks only reorders the 4 x 4 patches, and a ViT without positional embeddings does not depend on patch order (see Part 3, Q3). Positional embeddings add about 6.6 points (59.4 to 66.0) on the original test set.

## Quadratic Memory Scaling

| Image Size | Patch Tokens | Tokens incl. [CLS] | QK^T Entries |
|---|---|---|---|
| 32 x 32 | 64 | 65 | 4,225 |
| 64 x 64 | 256 | 257 | 66,049 |

---

# Part 2: Handwritten Analytical Trace

Solved by hand with d1 = 5 and d2 = 6 (written on paper for submission). The values are written here for reference.

Patches: x1 = [5 0], x2 = [0 6], x3 = [1 1]. Projection matrix E = [[1, 1], [2, 0]].

## 1. Linear Projection & Positional Encoding

Each embedding is z = x E (row vector times matrix).

- z1 = [5 0] E = [5(1) + 0(2), 5(1) + 0(0)] = **[5 5]**
- z2 = [0 6] E = [0(1) + 6(2), 0(1) + 6(0)] = **[12 0]**
- z3 = [1 1] E = [1(1) + 1(2), 1(1) + 1(0)] = **[3 1]**
- z0 = [1 0] (given [CLS] token)

Adding Epos = [[0, 0], [1, 0], [0, 1], [1, 1]] row by row:

- Row 0: [1 0] + [0 0] = [1 0]
- Row 1: [5 5] + [1 0] = [6 5]
- Row 2: [12 0] + [0 1] = [12 1]
- Row 3: [3 1] + [1 1] = [4 2]

```
        | 1   0 |
Z0  =   | 6   5 |
        | 12  1 |
        | 4   2 |
```

## 2. Scaled Self-Attention Score Matrix

With W_Q = I, Q = Z0 W_Q = Z0.

With W_K = [[1, 0], [0, 0]], K = Z0 W_K keeps only the first column of Z0:

```
        | 1   0 |
K   =   | 6   0 |
        | 12  0 |
        | 4   0 |
```

Since the second column of K is zero, (QK^T)_ij = Q_i1 x K_j1 = a_i a_j with a = [1, 6, 12, 4]:

```
          | 1    6    12    4  |
Q K^T  =  | 6    36   72    24 |
          | 12   72   144   48 |
          | 4    24   48    16 |
```

Dividing by sqrt(2) = 1.4142 and rounding to two decimals:

```
          | 0.71    4.24    8.49    2.83  |
S      =  | 4.24    25.46   50.91   16.97 |
          | 8.49    50.91   101.82  33.94 |
          | 2.83    16.97   33.94   11.31 |
```

## 3. Positional Permutation Analysis

After swapping the positional embeddings of Patch 1 and Patch 2, Epos = [[0, 0], [0, 1], [1, 0], [1, 1]]:

- Row 0: [1 0]
- Row 1: [5 5] + [0 1] = [5 6]
- Row 2: [12 0] + [1 0] = [13 0]
- Row 3: [4 2]

```
        | 1   0 |
Z0' =   | 5   6 |
        | 13  0 |
        | 4   2 |
```

Now a' = [1, 5, 13, 4], so the new scaled score matrix is:

```
          | 0.71    3.54    9.19    2.83  |
S'     =  | 3.54    17.68   45.96   14.14 |
          | 9.19    45.96   119.50  36.77 |
          | 2.83    14.14   36.77   11.31 |
```

**Effect on the [CLS] row.** The CLS row changes from [0.71, 4.24, 8.49, 2.83] to [0.71, 3.54, 9.19, 2.83]. The [CLS] query is unchanged (Q_0 = [1 0]), so only the keys change. Because W_K keeps only the first coordinate, the swap matters only through the first column: Patch 1's key drops from 6 to 5 (its score falls from 4.24 to 3.54) and Patch 2's key rises from 12 to 13 (its score rises from 8.49 to 9.19). The scores for [CLS] itself and Patch 3 do not change. So the same image content now gets different attention just because it sits at a different position, which shows that attention depends on position through Epos.

---

# Part 3: Conceptual Analysis & Viva Defense

## 1. The Inductive Bias Trap

**Expected textbook argument.** A CNN builds its features from small local receptive fields, so it mainly picks up local texture and edges. A ViT uses global self-attention and positional embeddings, so in theory it relates all patches to each other and depends on the global layout (shape) of the object. If the layout is scrambled, the ViT should lose the spatial/shape cues it relies on, while a texture-driven CNN should survive.

**What my experiment actually showed.** The opposite happened. The CNN dropped from 74.2% to 46.8% (drop 27.4), while the Mini-ViT dropped only from 66.0% to 64.6% (drop 1.4). This held over 5 different shuffles (CNN 47.6 +/- 2.15, ViT 62.9 +/- 1.07). I report the measured result and explain it:

- **The CNN head is position-specific.** The classifier is a linear layer on the flattened 4 x 4 x 128 feature map, so every spatial location has its own weights. After shuffling, the features end up at locations the head did not expect. Also, shuffling creates artificial edges at the block boundaries, and with three conv+pool stages the receptive field (about 22 x 22 pixels) is larger than one 8 x 8 block, so many receptive fields see these fake edges.
- **The ViT here behaves close to a bag of patches.** With only 2,000 training images and 10 epochs it learns mostly what the patches look like (colour and texture statistics, for example blue sky for airplanes) and uses position only weakly. The ablation supports this: removing positional embeddings completely costs only 6.6 points (66.0 to 59.4). Each 4 x 4 patch also stays intact inside its 8 x 8 block, so the patch embeddings are unchanged and only their positions move. The attention maps show [CLS] following the cat patches wherever they land.

So in this experiment the sharper drop belongs to the CNN. The shape/spatial sensitivity argument for ViT is correct in principle for a ViT that has learned strong positional structure from lots of data, but this small ViT mostly did not.

## 2. Small-Data Regime Bottleneck

A ViT has very few built-in assumptions about images. Every spatial relationship has to be learned from data, and self-attention over patches needs a lot of examples to learn this. With only 2,000 images it overfits or stays under-trained, while a compact CNN already has a strong prior and learns quickly (in my run CNN 74.2% vs ViT 66.0%, with the ViT's training accuracy also lagging).

The two spatial inductive biases built into CNNs that a ViT must learn from data:

1. **Locality**: each output depends on a small neighbourhood (local receptive field), so nearby pixels are related first.
2. **Translation equivariance (weight sharing)**: the same filter is applied at every position, so a pattern is detected wherever it appears and with far fewer parameters.

## 3. Ablating Positional Embeddings (Epos = 0)

A ViT without positional embeddings treats its input patches as an **unordered set (multiset)**, not an ordered sequence. Self-attention is permutation-equivariant: for any permutation matrix P, SelfAttention(P X) = P SelfAttention(X), because softmax(P Q K^T P^T) = P softmax(Q K^T) P^T. With the [CLS] token as the readout, the final prediction is permutation-invariant: f(P X) = f(X). The model cannot tell where a patch came from, only which patches are present. This explains why it can still do well on texture-dominated data, and in my experiment its accuracy was identical (59.4%) on original and shuffled test images.

## 4. Quadratic Memory Scaling

Going from 32 x 32 to 64 x 64 with a fixed 4 x 4 patch size:

- **Patch tokens:** N = (64 / 4)^2 = 16^2 = **256** tokens (257 with the [CLS] token), compared with (32 / 4)^2 = 64 before.
- **Attention matrix entries:** QK^T is N x N, so entries go from 64^2 = 4,096 to 256^2 = 65,536.

Factor = 256^2 / 64^2 = (256 / 64)^2 = 4^2 = **16x**. The number of tokens grows 4x (the image area is 4x larger), and the attention matrix grows with the square of the token count. (Counting [CLS], 257^2 / 65^2 = 66,049 / 4,225 = 15.6, which is about 16.)

---

## How to Reproduce

1. Open `ViT_vs_CNN.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells. CIFAR-10 is downloaded automatically.
3. The last cell saves all figures and tables and bundles them into `assets.zip`.
