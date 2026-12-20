# Osteoporosis Screening from Knee X-rays with CLAHE Augmentation and Deep Learning

Binary classification of knee radiographs (**Normal** vs **Osteoporosis**) with a custom nine-layer CNN and two ImageNet-pretrained networks (ResNet50, InceptionResNetV2). Global histogram equalization (HE) and Contrast-Limited Adaptive Histogram Equalization (CLAHE) are used only as augmentation, and the train/validation/test split is made **before** any processing, so no copy of a test image is ever seen in training.

> **Research code, not a medical device.** The models are a proof of concept for opportunistic screening on routine knee X-rays. They are not validated for clinical use and do not replace DXA (the reference standard for bone mineral density).

This work started as a capstone project in the M.S. in Applied Artificial Intelligence program at the University of San Diego and was extended into a journal manuscript.

## Paper

**Osteoporosis Screening from Knee Radiographs with CLAHE-Based Augmentation and Transfer-Learned CNNs: A Leakage-Safe Evaluation**
Sergey Ostrovsky and Massimiliano Repupilli.
*Manuscript submitted to the Journal of Imaging Informatics in Medicine (Springer), 2026.* Preprint and DOI links will be added here when available.

Besides the experiments in this notebook, the paper gives a numerical interpretation of CLAHE: its interpolated tile mapping is equivalent to bilinear (Q4) finite-element interpolation of the tile contrast mappings, which explains why CLAHE output is continuous across tiles while its gradient is not. That part is analytical and has no separate code here.

## Authors

- **Sergey Ostrovsky**, alumnus, M.S. in Applied Artificial Intelligence, University of San Diego, San Diego, CA, USA. ORCID [0009-0000-9823-0709](https://orcid.org/0009-0000-9823-0709)
- **Massimiliano Repupilli** (corresponding author), alumnus, M.S. in Applied Artificial Intelligence, University of San Diego; Adjunct Faculty, Department of Mechanical Engineering, California State Polytechnic University, Pomona, CA, USA. ORCID [0009-0005-8911-0971](https://orcid.org/0009-0005-8911-0971). Contact: mrepupilli@cpp.edu

## Dataset

[Osteoporosis Knee X-ray Dataset](https://www.kaggle.com/datasets/stevepython/osteoporosis-knee-xray-dataset) on Kaggle: 372 knee radiographs, 186 normal and 186 osteoporosis (JPEG/PNG, varying size and aspect ratio).

The images are **not** included in this repository. The dataset page does not document where the images were acquired, how the labels were assigned (DXA, ultrasound or clinical judgement) or under what licence they are released ("Unknown"), so please download them from Kaggle and follow Kaggle's terms. The notebook expects the Kaggle layout:

```
/kaggle/input/osteoporosis-knee-xray-dataset/
├── normal/normal/            (186 images)
└── osteoporosis/osteoporosis/ (186 images)
```

## Method

1. **Split first (leakage-safe).** For each class, 30% of the original images go to the test set, and the remaining images are split 70/30 into training and validation (`train_test_split`, `random_state=42`). Result: **182 training / 78 validation / 112 test** originals (91 / 39 / 56 per class).
2. **Augment training and validation only (×18).** Each grayscale image at full resolution is kept as is, equalized with HE (`cv2.equalizeHist`) and enhanced with CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`). Each of the three versions gets six geometric transforms: identity, horizontal flip, vertical flip, 90° clockwise, 90° counter-clockwise and 180°. This gives 3,276 training and 1,404 validation images. **Test images are not augmented or enhanced.**
3. **Input.** All images, test images included, are resized to 224 × 224 (nearest-neighbour, aspect ratio not preserved, black padding not removed), loaded as 3-channel images with the gray channel replicated, and scaled to [−1, 1].
4. **Models.**

| Model | Weights | Head | Optimizer | Learning rate |
|---|---|---|---|---|
| Custom CNN (9 conv layers, 512→2048 filters, ReLU + BatchNorm, 5 max-pooling layers, 2 × Dense 4096, ≈182 M parameters) | random | dropout 0.2, softmax 2 | SGD | 1e-5 |
| ResNet50 | ImageNet, all layers fine-tuned | GAP, dropout 0.2, softmax 2 | Adam | 1e-5 |
| InceptionResNetV2 | ImageNet, all layers fine-tuned | GAP, dropout 0.2, softmax 2 | Adam | 1e-5 |

5. **Training.** Categorical cross-entropy, batch size 8, no learning-rate schedule. Early stopping on validation accuracy (patience 6, best weights restored). Each model is trained in two consecutive stages of up to 30 epochs (CNN) or 20 epochs (pretrained models), the second continuing from the weights restored at the end of the first. Run on Kaggle with an NVIDIA Tesla P100 GPU, Python 3.10, TensorFlow / Keras 3.

## Results (held-out test set, 112 original images, 56 per class)

| Model | Accuracy | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|
| **InceptionResNetV2** | **71.4%** (62.5–79.0) | 76.8% (64.2–85.9) | 66.1% (53.0–77.1) | 0.69 | 0.73 |
| Custom CNN | 67.9% (58.7–75.8) | 69.6% (56.7–80.1) | 66.1% (53.0–77.1) | 0.67 | 0.68 |
| ResNet50 | 56.2% (47.0–65.1) | 46.4% (34.0–59.3) | 66.1% (53.0–77.1) | 0.58 | 0.51 |

Osteoporosis is the positive class; 95% Wilson confidence intervals in parentheses. The intervals of InceptionResNetV2 and the custom CNN overlap widely, and ResNet50's includes chance level. Class probabilities were not saved, so ROC/AUC is not reported.

All three models reached close to 100% training accuracy, while validation accuracy of the final models was 70.3% (InceptionResNetV2), 67.0% (custom CNN) and 58.6% (ResNet50): the models overfit strongly despite augmentation and dropout.

These numbers are far below the 86–97% previously reported on this dataset. At least one of those studies augmented the images before splitting, so near-copies of test images ended up in training. Our earlier course-project results (about 90%) had the same problem, which is why we redid the split and report these figures instead.

### About the stacked ensemble cell

The notebook still contains a stacked-ensemble cell (a linear-regression meta-learner). That meta-learner is fit on the **test set**, so its score (about 76%) is not a valid estimate and is **not reported in the paper**. Please do not use or cite it. The trained models are not available, so the ensemble could not be refit on validation data. A valid ensemble would fit the meta-learner on the validation set, or use simple soft voting.

## Limitations

- Small dataset (372 images) from a single public source, with no patient identifiers, so no patient-level split or external validation; near-duplicate images were not screened for.
- Unknown labelling reference standard (not necessarily DXA).
- One split, one training run, one random seed; no cross-validation.
- No ablation, so the contribution of CLAHE/HE augmentation is not isolated.
- Whole radiographs are resized without preserving aspect ratio or cropping to the knee joint; training batches are not shuffled (`shuffle=False`).
- Specificity is 66% for every model, so about one in three normal knees would be flagged.
- Binary task only: osteopenia is not modelled, and no clinical covariates (age, sex, BMI) are used.

## Repository structure

```
.
├── osteoporosis-knee-xray-clahe-code.ipynb   # final notebook (split, augmentation, training, evaluation)
├── LICENSE
└── README.md
```

## How to run

**On Kaggle (recommended):** open the notebook in Kaggle, add the dataset above as input, turn on a GPU accelerator and run all cells.

**Locally:** place the dataset in the folder layout shown above (or change the paths at the top of the notebook), then:

```bash
pip install tensorflow keras opencv-python numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook osteoporosis-knee-xray-clahe-code.ipynb
```

A GPU is strongly recommended; the custom CNN has about 182 million parameters.

## How to cite

If you use this code, please cite the paper (details will be updated on publication):

```bibtex
@unpublished{ostrovsky_repupilli_osteo_knee_clahe,
  title  = {Osteoporosis Screening from Knee Radiographs with CLAHE-Based Augmentation and Transfer-Learned CNNs: A Leakage-Safe Evaluation},
  author = {Ostrovsky, Sergey and Repupilli, Massimiliano},
  note   = {Manuscript submitted to the Journal of Imaging Informatics in Medicine},
  year   = {2026}
}
```

## License

Code: MIT License (see `LICENSE`). The dataset is not covered by this licence; see its Kaggle page.

## Acknowledgements

We thank the faculty of the University of San Diego M.S. in Applied Artificial Intelligence program, where this project began, and the creator of the Kaggle dataset.

## Contributing

Issues and pull requests are welcome, especially a cross-validated re-run, a CLAHE/HE ablation, cropping to the knee joint, or a properly validated ensemble.
