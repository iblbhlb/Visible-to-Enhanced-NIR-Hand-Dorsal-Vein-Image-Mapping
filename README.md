# Visible-to-Enhanced NIR Hand Dorsal Vein Image Mapping

Code for the paper *"Visible-to-Enhanced NIR Hand Dorsal Vein Image Mapping via Paired Acquisition and Gabor-Regularized Conditional GANs"*.

This repository implements an RGB-to-enhanced-NIR dorsal-hand vein mapping model: a conditional GAN (Pix2Pix-style) framework trained with a **Gabor-response consistency loss** that preserves thin, oriented vein structures, together with a paired RGB–NIR acquisition and homography-based alignment protocol.

The training/testing pipeline is built on [junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) (BSD license retained, see `LICENSE`).

## Repository contents

| Path | Description |
| --- | --- |
| `train.py`, `test.py` | Training / testing entry points |
| `models/pix2pix_model.py` | Pix2Pix model with the Gabor-response consistency loss (`gabor_loss`) and Gabor-fused supervision target |
| `outfile.npy` | Precomputed Gabor filter bank (3 scales × 8 orientations). **Must stay in the repository root**; run all commands from the repository root so the relative path resolves |
| `data/`, `options/`, `util/` | Dataset loading (aligned A\|B pairs), training options, utilities |
| `scripts/eval_downstream/` | Proxy downstream evaluation: vein-region saliency (F1/IoU/VCI) and 1:N matching against NIR gallery templates. Outputs the downstream-evaluation table of the paper (`.tex` + metrics JSON + EN/ZH result snippets) |
| `sample_data/` | 20 anonymized paired samples from held-out test subjects (400×200 A\|B concatenated images: left = RGB input, right = Gabor-enhanced NIR target) |

## Dataset

The full dataset contains **1,540 paired images from 140 distinct subjects**, split in a subject-disjoint manner into 112 training and 28 held-out test subjects (each subject contributes one original capture and ten augmented views). Because the images are identifiable biometric data collected under institutional consent that restricts public sharing, only the 20 sample pairs above are released; the acquisition, registration, and augmentation protocol is described in the paper.

## Environment

- Python 3.9+ with PyTorch, torchvision, OpenCV (`opencv-python`), NumPy; see `requirements.txt` / `environment.yml`
- CPU-only training/testing works (the paper's experiments were run with `--gpu_ids -1`)

## Usage

All commands are run from the repository root. Prepare the dataset as a folder of A\|B concatenated pairs (see `sample_data/` for the format), then:

```bash
# Train (generator: 9-block ResNet; loss = cGAN + 100 * L1 + 1 * Gabor)
python train.py --dataroot <path-to-AB-folder> --name <experiment-name> \
    --model pix2pix --netG resnet_9blocks --gpu_ids -1

# Train a vanilla Pix2Pix baseline (without the Gabor term) for comparison
python train.py --dataroot <path-to-AB-folder> --name pix2pix_baseline \
    --model pix2pix --netG resnet_9blocks --lambda_gabor 0 --gpu_ids -1

# Test
python test.py --dataroot <path-to-AB-folder> --name <experiment-name> \
    --model test --num_test <N>

# Proxy downstream evaluation (requires test outputs of both the proposed
# model and a vanilla Pix2Pix baseline; see scripts/eval_downstream/)
python scripts/eval_downstream/evaluate.py \
    --test_dataroot <path-to-AB-folder>/test \
    --ours_results <ours-results-folder> \
    --pix2pix_results <baseline-results-folder> \
    --output_dir ./results/downstream_eval
```

On Windows, `scripts/eval_downstream/run_downstream_eval.ps1` wraps the last step (adjust the dataset and results paths at the top of the script first).

## Pretrained weights

The pretrained generator of the proposed model (`latest_net_G.pth`, ~46 MB) is provided as a GitHub Release attachment of this repository for benchmark replication.

## Citation

If you use this code, please cite our paper (the BibTeX entry will be added upon publication).
