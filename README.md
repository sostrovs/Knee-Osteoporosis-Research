# Osteoporosis Screening from Knee X-rays with CLAHE Augmentation and Deep Learning

Binary classification of knee radiographs (**Normal** vs **Osteoporosis**) with a custom CNN and two transfer-learned networks (ResNet50, InceptionResNetV2). Histogram equalization (HE) and Contrast-Limited Adaptive Histogram Equalization (CLAHE) are used as augmentation, and the train/validation/test split is made **before** augmentation so that no copy of a test image is ever seen in training.

> **Research code, not a medical device.** The models are a proof of concept for opportunistic screening on routine knee X-rays. They are not validated for clinical use and do not replace DXA (the reference standard for bone mineral density).

This work started as our capstone project for the M.S. in Applied Artificial Intelligence at the University of San Diego and was extended into a journal manuscript.

## Paper

**Osteoporosis Screening from Knee Radiographs with CLAHE-Based Augmentation and Transfer-Learned CNNs: A Leakage-Safe Evaluation**
Sergey Ostrovsky and Massimiliano Repupilli. _Manuscript under review._ (Preprint and DOI links will be added here.)

## Authors

- **Sergey Ostrovsky**, M.S. in Applied Artificial Intelligence, University of San Diego (corresponding author)
- **Massimiliano Repupilli**, M.S. in Applied Artificial Intelligence, University of San Diego; Department of Mechanical Engineering, California State Polytechnic University, Pomona

## Dataset

[Osteoporosis Knee X-ray Dataset](https://www.kaggle.com/datasets/stevepython/osteoporosis-knee-xray-dataset) on Kaggle: 372 knee radiographs, 186 normal and 186 osteoporosis.

The images are **not** included in this repository. The dataset page lists its licence as "Unknown", so please download it from Kaggle and follow Kaggle's terms. The notebook expects the Kaggle layout:

```
/kaggle/input/osteoporosis-knee-xray-dataset/
├── normal/normal/            (186 images)
└── osteoporosis/osteoporosis/ (186 images)
```

## Method

1. **Split first (leakage-safe).** For each class, 30% of the original images go to the test set, and the remaining images are split 70/30 into training and validation (`train_test_split`, `random_state=42`). Result: **182 training / 78 validation / 112 test** originals (91 / 39 / 56 per class).
2. **Augment training and validation only (×18).** Each grayscale image at full resolution is kept as is, equalized with HE (`cv2.equalizeHist`) and enhanced with CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`). Each of the three versions gets six geometric transforms: identity, horizontal flip, vertical flip, 90° clockwise, 90° counter-clockwise and 180°. This gives 3,276 training and 1,404 validation images. **Test images are not augmented.**
3. **Input.** Images are resized to 224 × 224 (nearest-neighbour, aspect ratio not preserved, no cropping), loaded as 3-channel RGB and scaled to [−1, 1].
4. **Models.**

| Model                                                                                      | Weights                        | Head                        | Optimizer | Learning rate |
| ------------------------------------------------------------------------------------------ | ------------------------------ | --------------------------- | --------- | ------------- |
| Custom CNN (9 conv layers, 512→2048 filters, BatchNorm, 2 × Dense 4096, ≈182 M parameters) | random                         | dropout 0.2, softmax 2      | SGD       | 1e-5          |
| ResNet50                                                                                   | ImageNet, all layers trainable | GAP, dropout 0.2, softmax 2 | Adam      | 1e-5          |
| InceptionResNetV2                                                                          | ImageNet, all layers trainable | GAP, dropout 0.2, softmax 2 | Adam      | 1e-5          |

5. **Training.** Batch size 8; early stopping on validation accuracy (patience 6, best weights restored); `fit()` run in two consecutive stages of up to 30 epochs (CNN) or 20 epochs (pretrained models). Run on Kaggle with a Tesla P100 GPU, Python 3.10, TensorFlow / Keras 3.

## Results (held-out test set, 112 original images)

| Model                 | Accuracy (95% CI)     | Sensitivity | Specificity |
| --------------------- | --------------------- | ----------- | ----------- |
| **InceptionResNetV2** | **71.4%** (62.5–79.0) | 76.8%       | 66.1%       |
| Custom CNN            | 67.9% (58.7–75.8)     | 69.6%       | 66.1%       |
| ResNet50              | 56.2% (47.0–65.1)     | 46.4%       | 66.1%       |

Confidence intervals are Wilson score intervals. Osteoporosis is the positive class.

These numbers are lower than the 85–97% often reported on this dataset. Many of those studies augment images before splitting, so near-copies of test images end up in training. Our earlier course-project results (about 90%) had the same problem, which is why we redid the split and report these figures instead.

### About the stacked ensemble cell

The notebook still contains a stacked-ensemble cell (a linear-regression meta-learner). That meta-learner is fit on the **test set**, so its score (about 76%) is not a valid estimate and is **not reported in the paper**. Please do not use or cite it. A valid ensemble would fit the meta-learner on the validation set, or use simple soft voting.

## Limitations

- Small dataset (372 images) from a single public source, with no information on how images were acquired or labelled.
- One run with one random seed; no cross-validation.
- Training batches are not shuffled (`shuffle=False`).
- Whole radiographs are resized without cropping to the knee joint.
- No external validation set and no DXA-based labels.

## Repository structure

```
.
├── notebook36ce0d11ff.ipynb   # final notebook (split, augmentation, training, evaluation)
├── requirements.txt           # optional, for running outside Kaggle
├── LICENSE
└── README.md
```

## How to run

**On Kaggle (recommended):** open the notebook in Kaggle, add the dataset above as input, turn on a GPU accelerator and run all cells.

**Locally:** place the dataset in the folder layout shown above (or change the paths at the top of the notebook), then:

```bash
pip install tensorflow keras opencv-python numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook notebook36ce0d11ff.ipynb
```

A GPU is strongly recommended; the custom CNN has about 182 million parameters.

## How to cite

If you use this code, please cite the paper (details will be updated on publication):

```bibtex
@article{osteo_knee_clahe,
  title   = {Osteoporosis Screening from Knee Radiographs with CLAHE-Based Augmentation and Transfer-Learned CNNs: A Leakage-Safe Evaluation},
  author  = {Ostrovsky, Sergey and Repupilli, Massimiliano},
  journal = {Under review},
  year    = {2026}
}
```

## License

Code: MIT License (see `LICENSE`). The dataset is not covered by this licence; see its Kaggle page.

## Acknowledgements

We thank the University of San Diego M.S. in Applied Artificial Intelligence program, where this project began, and the creator of the Kaggle dataset.

## Contributing

Issues and pull requests are welcome, especially a cross-validated re-run, cropping to the knee joint, or a properly validated ensemble.
