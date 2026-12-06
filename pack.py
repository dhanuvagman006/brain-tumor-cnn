"""Zip the project for upload to Colab (excludes venv, data, outputs)."""
import os
import zipfile

SKIP = {".venv", "data", "outputs", "__pycache__", ".git"}
with zipfile.ZipFile("brain_tumor_cnn.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            if f.endswith(".zip"):
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, "."))
print("wrote brain_tumor_cnn.zip")
