<h1 align="center">FoundCAC</h1>

<p align="center">
  <strong>Towards Blind Lens Aberration Correction via Large LensLib Pre-training and Discrete Degradation Priors</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2511.17126"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.17126-b31b1b"></a>
  <a href="https://huggingface.co/datasets/Strange97/OmniLens2"><img alt="OmniLens2 dataset" src="https://img.shields.io/badge/Dataset-OmniLens2-FFD21E"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-2F6F9F"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

FoundCAC corrects optical aberrations from a single RGB image. It learns a discrete codebook of point spread function (PSF) features, then uses that codebook to guide restoration from RGB inputs.

## Installation

Run the following commands from the repository root. For GPU runs, install a CUDA-enabled PyTorch build that matches your system. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
conda create -n vqcac python=3.9
conda activate vqcac
python -m pip install -r requirements.txt
```

## Inference

1. Place a Stage 2 checkpoint at `weights/net_g_stage2.pth`, or set `path.pretrain_network_g` to its location. You can produce this checkpoint by following the training steps below.
2. Put your RGB images in `inputs/`, or set `datasets.test_0.dataroot_lq` to your image directory in the test configuration. [Inference configuration](options/test/VQCAC/SwinUnet/test_reallens_snap.yml)
3. Run inference from the repository root.

```bash
python -m basicsr.test -opt options/test/VQCAC/SwinUnet/test_reallens_snap.yml
```

The default configuration saves restored PNGs to `results/FoundCAC_RealLens/visualization/inputs/`.

## Training

### Prepare OmniLens2

Download the training data and set the paths under `datasets.train` in both YAML files. [OmniLens2 on Hugging Face](https://huggingface.co/datasets/Strange97/OmniLens2) · [Stage 1 configuration](options/train/VQCAC/SwinUnet/train_stage1.yml) · [Stage 2 configuration](options/train/VQCAC/SwinUnet/train_stage2.yml)

```text
datasets/OmniLens2/train/
├── ab/              # Aberrated images
├── gt/              # Sharp reference images
├── label/           # One <input_stem>.txt file per input image
├── psf_sfr/         # PSF tables
└── meta_info.csv    # lq_path,gt_path
```

The CSV paths are relative to `ab/` and `gt/`, respectively. The first line of each label file specifies the corresponding PSF table path relative to `psf_sfr/`.

### Train in two stages

| Stage | Training objective |
| --- | --- |
| **1 · Learn the PSF codebook** | Learn the codebook and restoration network using ground-truth PSFs. |
| **2 · Restore from RGB** | Initialize from the Stage 1 checkpoint and learn to predict PSF features from RGB with the codebook frozen. |

The training configurations default to two GPUs. For a single GPU, set `num_gpu: 1` in both files.

```bash
python -m basicsr.train -opt options/train/VQCAC/SwinUnet/train_stage1.yml
python -m basicsr.train -opt options/train/VQCAC/SwinUnet/train_stage2.yml
```

Stage 2 reads `experiments/FoundCAC_stage1/models/net_g_latest.pth` by default. To start from another Stage 1 checkpoint, update `path.pretrain_network_hq` in the Stage 2 configuration.

After Stage 2 finishes, point the inference configuration to `experiments/FoundCAC_stage2/models/net_g_latest.pth` or copy that checkpoint to the default inference path.

## Citation

```bibtex
@article{qian2025foundcac,
  title   = {Towards Blind Lens Aberration Correction via Large LensLib Pre-training and Discrete Degradation Priors},
  author  = {Qian, Xiaolong and Jiang, Qi and Gao, Yao and Sun, Lei and Yang, Kailun and
             Wang, Xian and Yi, Zhonghua and Li, Wenyong and Yang, Ming-Hsuan and
             Van Gool, Luc and Wang, Kaiwei},
  journal = {arXiv preprint arXiv:2511.17126},
  year    = {2025},
  doi     = {10.48550/arXiv.2511.17126}
}
```

## License and acknowledgements

The code is distributed under the Apache License 2.0. FoundCAC builds on BasicSR and SwinIR. [License](LICENSE) · [BasicSR](https://github.com/XPixelGroup/BasicSR) · [SwinIR](https://github.com/JingyunLiang/SwinIR) · [SwinIR license](LICENSE-SwinIR)
