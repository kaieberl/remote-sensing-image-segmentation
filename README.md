# Transformer-Based Remote Sensing Semantic Segmentation

<p align="center">
  <img src="docs/assets/result_comparison.png" alt="Qualitative comparison of UnetFormer, DC-Swin, and SAM predictions on OpenEarthMap Mini validation samples." width="100%">
</p>

<p align="center">
  <em>Segmentation results on OpenEarthMap Mini validation samples.</em>
</p>

This repository evaluates transformer-based semantic segmentation models on the OpenEarthMap Mini dataset. It includes training, evaluation, prediction, visualization, and a simple ensemble path for the report "Evaluation of Transformer-Based Models for Remote Sensing Semantic Segmentation."

## Training Setup

Remote-sensing segmentation differs from ordinary natural-image segmentation because classes can vary strongly in scale, appearance, shadows, and pixel frequency. The project compares models that mix local detail with wider image context:

- **UnetFormer** keeps a U-Net-like structure with convolutional layers, but adds transformer blocks in the decoder.
- **DC-Swin** uses Swin Transformer blocks more heavily and aggregates multi-scale encoder features in the decoder. It was included to test whether a more transformer-centric model improves semantic consistency on aerial imagery.
- **SAM ViT-B** was adapted as a no-prompt semantic segmentation baseline. The experiment uses SAM ViT-B image features and class-wise hypernetwork MLP heads to predict semantic masks. When `freeze_sam` is enabled, only those class-wise mask heads are trained; the SAM image encoder, prompt encoder, transformer decoder, output tokens, and upscaling path stay frozen.

## Dataset Preparation

Place OpenEarthMap Mini at:

```text
OpenEarthMap_Mini/
  train.txt
  val.txt
  test.txt
  <city>/
    images/*.tif
    labels/*.tif
```

Training images are randomly rotated and cropped to 512 x 512 for UnetFormer and DC-Swin to control memory cost while preserving local detail. Evaluation resizes images to 512 x 512 and optionally averages predictions over flipped variants.

The SAM experiment uses the ViT-B checkpoint because larger SAM variants are much more memory-intensive. It is fine-tuned at 1024 x 1024 with a batch size of 2, AdamW, cosine scheduling, and the same focal-plus-dice loss family.

The training objective is a weighted sum of focal loss and dice loss:

$$
\mathcal{L}_{mask}
= \lambda_{focal}\mathcal{L}_{focal}
+ \lambda_{dice}\mathcal{L}_{dice}
$$

$$
\mathcal{L}_{focal}
= - (1 - p_t)^\gamma \log(p_t)
$$

$$
\mathcal{L}_{dice}
= 1 - \frac{1}{C}
\sum_{c=1}^{C}
\frac{2\sum_i p_{i,c}y_{i,c} + \epsilon}
{\sum_i p_{i,c} + \sum_i y_{i,c} + \epsilon}
$$

The experiments use $\lambda_{focal} = 20.0$, $\lambda_{dice} = 1.0$, and $\gamma = 2.0$. Focal loss gives more weight to rare or hard classes, which is important in satellite imagery where roads, buildings, water, and vegetation can occupy very different pixel proportions. Dice loss directly rewards foreground overlap quality and complements the pixel-wise classification behavior of focal loss.

## Evaluation Setup

Flip test-time augmentation averages predictions over the original image and flipped variants. Let $x$ be the input image and $f_\theta$ be the model:

$$
P_{TTA}(x)
= \sum_{t \in \{\operatorname{Id}, \operatorname{hflip}, \operatorname{vflip}, \operatorname{hvflip}\}}
t^{-1}\left(\operatorname{softmax}(f_\theta(t(x)))\right)
$$

$$
\hat{y}(x) = \arg\max_c P_{TTA}(x)_c
$$

For UnetFormer this improved the reported mIoU from 0.60 to 0.62, suggesting that simple geometric ensembling makes predictions more robust without changing the model.

The DC-Swin + UnetFormer experiment uses the same direct probability-sum idea across both models:

$$
P_{ensemble}(x)
= \sum_{m \in \{\text{UnetFormer}, \text{DC-Swin}\}}
\sum_{t \in \{\operatorname{Id}, \operatorname{hflip}, \operatorname{vflip}, \operatorname{hvflip}\}}
t^{-1}\left(\operatorname{softmax}(f_m(t(x)))\right)
$$

$$
\hat{y}(x) = \arg\max_c P_{ensemble}(x)_c
$$

This naive ensemble scored worse than either model alone. The report suggests that when both models are confidently wrong, summing their probabilities can reinforce the wrong class instead of correcting the prediction.

## Results

| Model | Test mIoU |
| --- | ---: |
| UnetFormer | 0.62 |
| DC-Swin | 0.62 |
| DC-Swin + UnetFormer | 0.42 |
| SAM ViT-B semantic fine-tuning | 0.26 |

## Setup

```bash
uv sync --extra dev --python 3.12
```

SAM support uses Meta's original `segment-anything` repository, pinned to commit `6fdee8f2727f4506cfbbe553e23b895e27956588`.

Download the SAM ViT-B checkpoint:

```bash
mkdir -p sam_ckpt
wget -P sam_ckpt https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

## Training

```bash
uv run python train.py --config configs/unetformer_resnet50.yaml
uv run python train.py --config configs/dcswin_base.yaml
uv run python train.py --config configs/sam_vit_b_semantic.yaml
```

## Evaluation And Prediction

```bash
uv run python evaluate.py --config configs/sam_vit_b_semantic.yaml --checkpoint outputs/sam_vit_b_semantic/best.pth
uv run python predict.py --config configs/sam_vit_b_semantic.yaml --checkpoint outputs/sam_vit_b_semantic/best.pth --split test --out predictions/sam
uv run python visualize.py --config configs/sam_vit_b_semantic.yaml --checkpoint outputs/sam_vit_b_semantic/best.pth --out figures/sam_predictions.png
uv run python ensemble.py --config configs/eval_ensemble.yaml
```

## Acknowledgments

This repository assembles research code for the report "Evaluation of Transformer-Based Models for Remote Sensing Semantic Segmentation."

The codebase borrows from and adapts several open-source projects:

- OpenEarthMap dataset utilities and demo structure are adapted from the OpenEarthMap project.
- `UNetFormer` is adapted from Libo Wang's GeoSeg implementation.
- `DCSwin` is adapted from the DC-Swin remote-sensing semantic segmentation implementation and uses a Swin Transformer backbone.
- SAM support uses Meta's official Segment Anything code, pinned to commit `6fdee8f2727f4506cfbbe553e23b895e27956588`.
- The SAM semantic head follows the experiment design used in the report: no external prompts, SAM ViT-B image features, and class-wise mask prediction for OpenEarthMap. This was motivated by SAM's promptable mask decoder and by mask-classification segmentation work such as MaskFormer.
- The repository also includes a compact U-Net implementation for completeness and uses focal loss in the semantic segmentation training objective.
- Baseline backbones use `timm` / PyTorch Image Models.
