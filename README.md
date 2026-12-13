# TF Flowers classification

MSML603 term project on five-way flower classification. The project compares three classical models using the same hand-crafted features and data splits. A majority-class classifier gives a reference score. An ImageNet-pretrained ResNet-18 contributes a transfer-learning comparison with a frozen backbone and a trainable five-class head.

## Data and experimental design

The [TensorFlow Flowers dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers) contains 3,670 labeled RGB photographs. Download the [official archive](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz), which includes its image credit information. The repository carries the sample manifest and experiment results. A separate course ZIP contains the complete source and data archive.

The cleaning stage checks decoding and labels and identifies exact duplicates by decoded pixel digest. Cross-label exact duplicates are excluded. Candidate near duplicates use a 63-bit DCT perceptual hash, Hamming distance at most 6, and connected components. The candidate list is retained for visual review. All models use one roughly 80/20 group-separated development/test split and the same five stratified group folds. Cases in the same near-duplicate group always share a split and fold.

The classical feature sets are 48-dimensional normalized HSV histograms and those histograms concatenated with 1,764 HOG features. Logistic regression and RBF SVM fit a scaler inside each training fold. Random forests use 200 trees and compare maximum depths of 5, 10, and unrestricted. All tuning uses mean validation Macro-F1. Final test estimates use models refitted on the full development set. For ResNet-18, the checkpoint's ImageNet transforms are fixed and only the linear head is optimized. The common epoch is chosen by the mean validation Macro-F1 over five folds.

## Reproduce a run

Use Python 3.12 and install the project's dependencies. Install a compatible [PyTorch and Torchvision build](https://pytorch.org/get-started/locally/) for your device as well. The Windows smoke environment uses Torch 2.8 and Torchvision 0.23. The H200 worker uses its existing CUDA-enabled versions. Save the [official ResNet-18 checkpoint](https://download.pytorch.org/models/resnet18-f37072fd.pth) as assets/resnet18-f37072fd.pth.

```bash
python -m pip install -r requirements.txt
python -m flowers extract --archive data/flower_photos.tgz --destination data
python -m flowers prepare --archive data/flower_photos.tgz --data-root data/flower_photos --run-id flowers-001
python -m flowers classic --data-root data/flower_photos --run-id flowers-001
python -m flowers resnet --data-root data/flower_photos --weights assets/resnet18-f37072fd.pth --device cpu --run-id flowers-001
python -m flowers package --run-id flowers-001 --publish
```

For a single-GPU run, expose the permitted device with CUDA_VISIBLE_DEVICES and pass --device cuda. The worker runner binds the UUID of physical GPU 0 and requires a shared staging folder with inputs/flower_photos.tgz, inputs/resnet18-f37072fd.pth and an offline wheelhouse under inputs/wheels. Run it with bash scripts/run_worker.sh STAGING_FOLDER RUN_ID CODE_COMMIT. Its additional Linux wheels are scikit-image 0.25.2, imageio 2.37.0 and tifffile 2025.5.10.

## Read the results

- [Results](results/README.md) explains the published tables and the full ZIP. Each run supplies summary.csv for the seven traditional comparisons and ResNet.
- The classical CV CSVs hold each parameter trial and fold. The ResNet epochs CSV and TensorBoard events hold all training curves. The epoch summary identifies the selected common epoch.
- Every comparison has prediction rows for development validation and final test, a test confusion table, per-class metrics and a test error list. Class probabilities and SVM decision values have an explicit score_type.
- Device information is recorded alongside feature extraction, final fit and prediction timings. Predict times cover prediction from prepared features. All binary and text files in the full ZIP are inventoried with SHA-256 digests.

Start TensorBoard with tensorboard --logdir results/flowers-001/resnet/tensorboard. For the course archive, use python -m flowers course-package --archive data/flower_photos.tgz --output results/archives.

## Paper and figures

[Read the report and download the editable figures](https://github.com/yangjj007/TF_Flowers_MSML603/releases/tag/paper-v3). The eight-page report is followed by twelve supplementary pages. The [image credits](paper/Credits.txt) link the photographs to their authors and licenses. Page numbers in the standalone supplement follow the combined report.

Extract the original H200 release archive under results/ and the TF Flowers archive under data/. The course ZIP includes the run, original TGZ and ImageNet weights. In that ZIP, start with the extraction command above. Use a fresh run ID for retraining.

With Python 3.12 and compatible Torch and torchvision installed, run the following from the project root.

    python -m pip install -r visualization/requirements.txt
    python visualization/build.py
    cd paper
    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex

The build recomputes 10,000 paired group-bootstrap samples, four PCA projections, 20 figures, 13 tables and two editable PowerPoint diagrams. PCA uses the archived development embeddings. The Overleaf bundle includes precomputed PDF graphics. Select pdfLaTeX and main.tex.

Figure 3 uses the 75 fold-epoch records, excluding the 12 final refit epochs. In [the additional sensitivity plot](paper/figures/appendix/Sensitivity.pdf), small markers show five validation folds per setting, offset horizontally for visibility. Bands span one sample standard deviation.
