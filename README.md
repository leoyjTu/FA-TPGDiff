<div align="center">


<h2>FA-TPGDiff: Fine-Grained and Adaptive Triple-Prior Guided Diffusion for Image Restoration</h2>

<!-- <a href='https://arxiv.org/pdf/2608.16793'><img src='https://img.shields.io/badge/Paper-Arxiv-red'></a>  -->

[Yanjie Tu](https://scholar.google.com/citations?user=4vtRInUAAAAJ)<sup>1</sup> |
[Qingsen Yan](https://scholar.google.com/citations?user=BSGy3foAAAAJ)<sup>1,2,*</sup> |
Wei Tang<sup>3</sup> |
[Axi Niu](https://scholar.google.com/citations?user=5apnc_UAAAAJ)<sup>1</sup> |
[Haokui Zhang](https://scholar.google.com/citations?user=m3gPwCoAAAAJ)<sup>1</sup> |
[Jiantao Zhou](https://scholar.google.com/citations?user=mcROAxAAAAAJ)<sup>4</sup>

<sup>1</sup> Northwestern Polytechnical University · <sup>2</sup> Shenzhen Research Institute of Northwestern Polytechnical University<br>
<sup>3</sup>China Aerospace Science and Technology Corporation<br>
<sup>4</sup>State Key Laboratory of Internet of Things for Smart City, University of Macau

<sup>*</sup>Corresponding author: [Qingsen Yan](mailto:qingsenyan@nwpu.edu.cn)
</div>


![FA-TPGDiff](figs/Intro-com.png)

## ⏰ Update
- **2026.12.27**: Code and models are released.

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

Organize the datasets under the `datasets/` directory. `LQ` and `GT` denote degraded images and their corresponding clean images, respectively.

### Five-Task Image Restoration

The five-task setting (`5d`) includes deraining, dehazing, denoising, deblurring, and low-light enhancement.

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

### Nighttime Image Restoration

The nighttime setting (`night`) uses the AllWeatherNight dataset, covering both single and composite degradations.

```text
datasets/
├── train/
│   └── night/
│       ├── rain/          {LQ, GT}
│       ├── snow/          {LQ, GT}
│       └── drop/          {LQ, GT}
└── val/
    └── night/
        ├── rain_scene/    {LQ, GT}
        ├── snow_scene/    {LQ, GT}
        ├── single_rain/   {LQ, GT}
        └── ...
```

### Data Generation

Generate `datasets/priors_train.csv` and `datasets/priors_val.csv` for Stage I using the command corresponding to your experimental setting.

```bash
# Five-task image restoration
python scripts/generate_data.py --degradations 5d

# Nighttime image restoration
python scripts/generate_data.py --degradations night
```

For Stage II, set `distortion` in `train.yml` and `test.yml` to `['5d']` or `['night']` accordingly.

## 🚀 Training

### Stage I · Fine-Grained Prior Learning

The [training script](tpgd/src/train.sh) trains the prior extractors using OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`).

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

Use the Stage II checkpoint (`universal-ir.pth`) with the corresponding Stage I priors. The default test split is `datasets/val/`.

```bash
cd universal-restoration/config/tpgd-sde
python test.py -opt=options/test.yml \
  --checkpoint ../../experiments/tpgd-sde/universal-ir/models/universal-ir.pth
```

## ✨ Qualitative Results

<summary><strong>Visual comparison under the five-task restoration.</strong></summary>
<br>
<p align="center">
  <img src="figs/5d.png" width="900">
</p>

<summary><strong>Visual comparison under the Nighttime weather.</strong></summary>
<br>
<p align="center">
  <img src="figs/night.png" width="900">
</p>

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

## 🔆 Contact
If you have any questions, please feel free to contact me at [yanjietu@mail.nwpu.edu.cn](mailto:yanjietu@mail.nwpu.edu.cn).

<details>
<summary>Statistics</summary>

![visitors](https://visitor-badge.laobi.icu/badge?page_id=leoyjTu/FA-TPGDiff)

</details>
