# FA-TPGDiff: Fine-Grained and Adaptive Triple-Prior Guided Diffusion for Image Restoration

[Yanjie Tu](https://github.com/leoyjTu)<sup>1</sup>, [Qingsen Yan](https://scholar.google.com/citations?user=BSGy3foAAAAJ)<sup>1,2,*</sup>, Wei Tang<sup>3</sup>, [Axi Niu](https://scholar.google.com/citations?user=5apnc_UAAAAJ)<sup>1</sup>, Haokui Zhang<sup>1</sup>, Jiantao Zhou<sup>4</sup>

<sup>1</sup> Northwestern Polytechnical University · <sup>2</sup> Shenzhen Research Institute of Northwestern Polytechnical University<br>
<sup>3</sup> China Aerospace Science and Technology Corporation · <sup>4</sup> University of Macau<br>
<sup>*</sup> Corresponding author

## 📖 Method Overview

FA-TPGDiff extends TPGDiff for all-in-one image restoration. **Fine-Grained Prior Learning (FPL)** uses multiband statistics to characterize degradation effects and aligns semantic features and multiscale neighborhood relations across paired images. **Adaptive Prior Modulation (APM)** adjusts how the three priors guide the denoising network as restoration progresses.

[![FA-TPGDiff architecture and training of the degradation, semantic, and structural priors](figs/overview.png)](figs/overview.png)

## 🛠️ Environment Setup

We recommend using conda to create a clean environment.

```bash
conda create -n dvanet python=3.10 -y
conda activate dvanet
```

Install PyTorch with CUDA 11.8:

```bash
pip install torch==2.4.0+cu118 torchvision==0.19.0+cu118 torchaudio==2.4.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

Install other dependencies:

```bash
pip install -r requirements.txt
```

## ⬇️ Dataset Preparation

The default five-task setting (`5d`) uses the same layout for `train` and `val`. Match degraded images (`LQ`) with clean targets (`GT`) by filename. For denoising, provide only clean images. The loader adds Gaussian noise online.

```text
datasets/
├── train/
│   ├── rainy/      {LQ, GT}
│   ├── hazy/       {LQ, GT}
│   ├── noisy/      {GT}
│   ├── blurry/     {LQ, GT}
│   └── low-light/  {LQ, GT}
└── val/            (same structure)
```

Generate `datasets/priors_train.csv` and `datasets/priors_val.csv` for Stage I.

```bash
python scripts/generate_data.py --degradations 5d
```

## 🚀 Training

### Stage I · Fine-Grained Prior Learning

The [training script](tpgd/src/train.sh) uses OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`) and trains the prior extractors for 5k iterations.

```bash
cd tpgd/src
bash train.sh
```

### Stage II · Diffusion restoration

Both [train.yml](universal-restoration/config/tpgd-sde/options/train.yml) and [test.yml](universal-restoration/config/tpgd-sde/options/test.yml) load `tpgd/src/logs/priors_B32_5k/checkpoints/best.pt` via `path.prior`.

```bash
cd universal-restoration/config/tpgd-sde
torchrun --standalone --nproc_per_node=2 train.py -opt=options/train.yml --launcher pytorch
```

## 🌍 Evaluation

Use the Stage II EMA checkpoint with its matching Stage I priors. The default test split is `datasets/val/`.

```bash
cd universal-restoration/config/tpgd-sde
python test.py -opt=options/test.yml \
  --checkpoint ../../experiments/tpgd-sde/universal-ir/models/universal-ir.pth
```

Restored images and `metrics.json` are saved in `universal-restoration/results/tpgd-sde/universal-ir/Test/`. The five-task scores average MUSIQ and MANIQA across tasks, using σ = 25 for denoising.

## ✨ Qualitative Results

[Summary](figs/Intro-com.pdf) · [Five-task restoration](figs/5d.png) · [Composite degradations](figs/cdd-11.png) · [Nighttime weather](figs/night.png)

## Citation

```bibtex
@misc{tu2026fatpgdiff,
  title  = {{FA-TPGDiff}: Fine-Grained and Adaptive Triple-Prior Guided Diffusion for Image Restoration},
  author = {Tu, Yanjie and Yan, Qingsen and Tang, Wei and Niu, Axi and Zhang, Haokui and Zhou, Jiantao},
  year   = {2026},
  url    = {https://github.com/leoyjTu/FA-TPGDiff}
}
```

## 💖 Acknowledgment

We thank the authors of [DA-CLIP](https://github.com/Algolzw/daclip-uir), [IR-SDE](https://github.com/Algolzw/image-restoration-sde), and [OpenCLIP](https://github.com/mlfoundations/open_clip) for sharing their code.

## 🔆 Contact· If you have any questions, please feel free to contact me at [yanjietu@mail.nwpu.edu.cn](mailto:yanjietu@mail.nwpu.edu.cn).
