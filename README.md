# Brain Tumor MRI Classification: a CNN Written From Scratch in TensorFlow

**NeuroResNet** sorts brain MRI slices into four classes: **glioma, meningioma, no tumor, pituitary**.
It is a residual CNN with Squeeze-and-Excitation channel attention and CBAM-style spatial attention. All of it is written by hand on raw TensorFlow ops (`tf.Variable`, `tf.nn.conv2d`, `tf.matmul`, …):

| Component | File | Notes |
|---|---|---|
| Conv2D, DepthwiseConv2D, Dense, BatchNorm, Dropout, pooling, SiLU | `src/layers.py` | Own variables and He/Glorot init. No `tf.keras.layers` |
| Squeeze-Excitation, Spatial Attention, Residual block, Stochastic depth | `src/layers.py` | Zero-init last BN γ, ResNet-D shortcut |
| NeuroResNet architecture | `src/model.py` | Stem → 4 stages (2-2-3-2 blocks) → 1×1 conv → [GAP‖GMP] → Dense |
| AdamW, warm-up + cosine LR, label-smoothed cross-entropy, EMA | `src/optim.py` | Decoupled weight decay on kernels only |
| Training loop | `src/train.py` | `tf.GradientTape`, MixUp/CutMix, best-checkpoint on val |
| Evaluation | `src/evaluate.py` | Accuracy, F1, κ, AUC, confusion matrix, ROC, TTA |
| Grad-CAM + inference | `src/predict.py` | Heat-map showing where the network looked |

No pretrained weights are used. The network learns everything from the MRI data.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (M. Nickparvar): 7,023 MRI images, 4 classes. It merges the Figshare, SARTAJ and Br35H datasets and is the standard benchmark for this task.

`src/data.py` preprocesses the data:
1. **Brain crop.** OpenCV thresholding plus the largest contour removes the black background, so the network sees anatomy, not padding.
2. **De-duplication.** The raw dataset contains images duplicated *between* its Training and Testing folders. Many published "99.x%" results are inflated by this leakage. Perceptual hashing finds them, and these are removed:
   * training images that also appear in the test set,
   * images that appear with two different labels,
   * duplicates within a split.
3. **Split.** Stratified 85/15 train/validation split of the Training folder. The official Testing folder is the held-out test set and is **never** used for model selection.

## Training recipe
- 224×224 grayscale input, normalised with training-set mean/std
- Augmentation: random resized crop, horizontal flip, ±15° rotation, brightness/contrast/gamma, MixUp/CutMix (switched off for the final 15% of epochs)
- AdamW (lr 1e-3, wd 0.05), 3-epoch warm-up then cosine decay, gradient clipping at 5
- Label smoothing 0.1, dropout 0.35, stochastic depth 0.1
- EMA of the weights (decay 0.999). Validation and the saved checkpoint use the EMA weights

## Run on Google Colab (recommended)
1. Zip this folder as `brain_tumor_cnn.zip`, leaving out `.venv`/`data`/`outputs` (`python pack.py` does this).
2. Open `notebooks/BrainTumor_Colab.ipynb` in Colab and set **Runtime ▸ Change runtime type ▸ GPU**.
3. Run all cells. The notebook uploads the zip, downloads the data, trains, evaluates, draws Grad-CAM, and lets you download `results.zip`.

## Run locally (Linux / WSL2 with a GPU)
```bash
pip install -r requirements.txt
python src/data.py                      # download + crop + dedupe + split
python src/train.py --epochs 60         # trains, saves outputs/best + outputs/saved_model
python src/evaluate.py --tta            # test-set metrics and plots
python src/predict.py scan.jpg          # prediction + Grad-CAM for your own image
python src/predict.py --gallery 16      # Grad-CAM grid of random test images
```

## Outputs (`outputs/`)
`best/ckpt*` (weights), `saved_model/` (deployable SavedModel), `history.csv`, `training_curves.png`,
`confusion_matrix_{plain,tta}.png`, `roc_curves_{plain,tta}.png`, `classification_report_*.txt`, `test_metrics.json`,
`predictions/gradcam_gallery.png`.

## Using the SavedModel
```python
import tensorflow as tf
m = tf.saved_model.load("outputs/saved_model")
out = m.signatures["serving_default"](images=x)   # x: [N,224,224,1] float32, normalised
out["probabilities"]
```

> ⚠️ This is a research and education project, not a medical device. It must not be used for diagnosis.
