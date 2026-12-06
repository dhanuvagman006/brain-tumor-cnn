"""Generates notebooks/BrainTumor_Colab.ipynb (run: python make_notebook.py)."""
import json
import os

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                               "outputs": [], "source": s.strip()})

md("""
# 🧠 Brain Tumor MRI Classification — CNN from scratch in TensorFlow

**NeuroResNet**: residual CNN + Squeeze-Excitation + spatial attention.
Every layer (Conv2D, BatchNorm, Dense, Dropout, SE, attention), the AdamW optimiser,
LR schedule, loss, EMA and Grad-CAM are written by hand with raw TensorFlow ops — no
`tf.keras.layers`, no pretrained weights.

**Dataset:** Brain Tumor MRI Dataset (Nickparvar, Kaggle) — 7,023 images,
4 classes: glioma · meningioma · no tumour · pituitary. Duplicates between the official
train and test folders are removed before training so the test accuracy is honest.

**Before running:** `Runtime ▸ Change runtime type ▸ GPU` (T4 is fine).
""")

md("## 1. Upload the project\nUpload `brain_tumor_cnn.zip` (the project folder zipped) when prompted, or clone it from your GitHub repo.")
code("""
import os
from google.colab import files
if not os.path.exists('/content/brain_tumor_cnn/src'):
    up = files.upload()                       # choose brain_tumor_cnn.zip
    !unzip -q -o {list(up)[0]} -d /content/brain_tumor_cnn
%cd /content/brain_tumor_cnn
!ls src
""")

md("## 2. Environment")
code("""
!pip -q install kagglehub
import tensorflow as tf
print('TensorFlow', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
""")

md("## 3. Download, crop, deduplicate & split the dataset")
code("!python src/data.py --out data/processed")

md("## 4. Inspect the model")
code("!cd src && python model.py")

md("## 5. Train (≈ 25–45 min on a T4)\nAll hyper-parameters are CLI flags — see `python src/train.py -h`.")
code("!python src/train.py --epochs 60 --batch 32 --lr 1e-3 --out outputs")

md("## 6. Evaluate on the held-out test set (with and without test-time augmentation)")
code("!python src/evaluate.py --tta --model_dir outputs --out outputs")
code("""
from IPython.display import Image, display
for f in ['training_curves.png', 'confusion_matrix_tta.png', 'roc_curves_tta.png']:
    display(Image(f'outputs/{f}', width=650))
""")

md("## 7. Explainability — Grad-CAM on random test scans")
code("""
!python src/predict.py --gallery 16 --model_dir outputs --out outputs/predictions
display(Image('outputs/predictions/gradcam_gallery.png', width=900))
""")

md("## 8. Try your own MRI scan")
code("""
up = files.upload()
for name in up:
    !python src/predict.py "{name}" --model_dir outputs --out outputs/predictions
    display(Image(f"outputs/predictions/{os.path.splitext(name)[0]}_pred.png", width=900))
""")

md("## 9. Download the trained model and results")
code("""
!zip -q -r results.zip outputs
files.download('results.zip')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
os.makedirs("notebooks", exist_ok=True)
json.dump(nb, open("notebooks/BrainTumor_Colab.ipynb", "w"), indent=1)
print("wrote notebooks/BrainTumor_Colab.ipynb")
