# CSARD: Compression-aware Synthetic image Analysis and Recognition Dataset

A benchmark dataset for compression-robust synthetic image detection, focusing on real-world social-media content moderation scenarios where images undergo aggressive lossy JPEG recompression.

---

## Overview

CSARD provides paired synthetic images, compressed variants, and latent supervision to support research on detecting AI-generated images under platform-imposed JPEG degradation. The dataset covers both GAN-based (StyleGAN2) and diffusion-model forgeries across multiple JPEG quality factors (QF 20, 40, 60, 80).

### Key Features

- **Compression-aware design**: Four JPEG quality factors (20, 40, 60, 80) simulating platform recompression pipelines.
- **Paired latent supervision**: W-space latent vectors are provided for GAN-generated images to support inversion-based detection methods.
- **Cross-generator coverage**: Includes both StyleGAN2-based GAN forgeries and diffusion-model forgeries.
- **High-resolution images**: GAN and real images are 1024×1024 pixels; diffusion-model images are 512×512 pixels.
- **Ready-to-use annotations**: CSV files link compressed images to their originals, latent codes, quality factors, and generator types.

---

## Dataset Structure

```
dataset/
├── annotations_train.csv      # 16,800 entries (GAN, training)
├── annotations_val.csv                 # 4,800 entries (GAN + Diffusion, validation)
├── annotations_test.csv                # 9,600 entries (GAN + Diffusion, test)
│
├── compress/                           # GAN compressed JPEG images
├── fake_origin/                        # GAN original PNG images
├── w_vectors/                          # GAN W-space latent vectors (.npy)
├── FFHQ/                               # Real face images (PNG)
├── compress_FFHQ/                      # Compressed real face images (JPEG)
├── dm_compress/                        # Diffusion-model compressed JPEG images
├── dm_fake_origin/                     # Diffusion-model original PNG images
```

---

## Annotation Format

Each annotation CSV contains the following columns:

| Column | Description |
|--------|-------------|
| `compress_img` | Path to the compressed JPEG image |
| `fake_origin_img` | Path to the uncompressed synthetic/original image |
| `w_vector` | Path to the W-space latent vector (GAN only; `None` for diffusion) |
| `quality` | JPEG quality factor: 20, 40, 60, or 80 |
| `type` | Generator type: `gan` or `dm` (diffusion model) |

### Example Row

```csv
compress_img,fake_origin_img,w_vector,quality,type
compress/fake_4090_q80.jpg,fake_origin/fake_4090.png,w_vectors/fake_4090.npy,80,gan
```

---

## Dataset Statistics

| Split | File | Total Entries | GAN | Diffusion | QF 20 | QF 40 | QF 60 | QF 80 |
|-------|------|---------------|-----|-----------|-------|-------|-------|-------|
| Train (GAN-only) | `annotations_train_gan_only.csv` | 16,800 | 16,800 | 0 | 4,200 | 4,200 | 4,200 | 4,200 |
| Validation (Mixed) | `annotations_val.csv` | 4,800 | 2,400 | 2,400 | 1,200 | 1,200 | 1,200 | 1,200 |
| Test (Mixed) | `annotations_test.csv` | 9,600 | 4,800 | 4,800 | 2,400 | 2,400 | 2,400 | 2,400 |

### Image Resolution

| Image Type | Resolution | Format |
|------------|------------|--------|
| GAN fake (`fake_origin/`, `compress/`) | 1024×1024 | PNG / JPEG |
| Real faces (`FFHQ/`, `compress_FFHQ/`) | 1024×1024 | PNG / JPEG |
| Diffusion fakes (`dm_fake_origin/`, `dm_compress/`) | 512×512 | PNG / JPEG |

### JPEG Compression

Compression is applied using the standard PIL JPEG encoder at quality factors 20, 40, 60, and 80. These values are chosen to approximate the aggressive recompression pipelines used by major social-media and messaging platforms.

---

## Usage

### Loading Annotations

```python
import pandas as pd

df = pd.read_csv('annotations_train.csv')
print(df.head())
```

### Loading an Image and Its Latent Code

```python
from PIL import Image
import numpy as np

row = df.iloc[0]
img = Image.open(row['compress_img'])
latent = np.load(row['w_vector']) if pd.notna(row['w_vector']) else None
```

### Train/Val/Test Splits

- **Training**: Use `annotations_train.csv` for supervised training on GAN data.
- **Validation**: Use `annotations_val.csv` for mixed-generator validation.
- **Testing**: Use `annotations_test.csv` for the full mixed-generator test set.

---

## Data Generation Pipeline

1. **GAN images**: Generated using a pretrained StyleGAN2 model on the FFHQ domain. Each image is paired with its corresponding W-space latent vector.
2. **Real images**: Sourced from FFHQ, used as authentic samples for training and evaluation.
3. **Diffusion images**: Generated using StableDiffusion1.5 to evaluate cross-generator generalization.
4. **Compression**: All images are compressed with standard JPEG at QF 20, 40, 60, and 80 to simulate platform degradation.

---


---

## License

This dataset is released for academic and research purposes. The synthetic images are generated from publicly available generative models; real face images are derived from the FFHQ dataset. Please ensure your use complies with the licenses of the original data sources and respects privacy and ethical guidelines.

---


