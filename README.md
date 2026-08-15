# GAN Face Generator

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

High-Quality Face Image Synthesis using PyTorch GANs & Interactive Flask Web UI.

---

## 📌 Project Description

A PyTorch-based Generative Adversarial Network (GAN) application for facial image synthesis trained on the CelebA dataset. Features deep convolutional architecture with batch normalization to eliminate image blurriness and generate sharp face images, alongside an interactive, modern glassmorphic Flask web UI for real-time latent space exploration, seed manipulation, image grid generation, and side-by-side model comparison.

---

## 🔎 Deep Line-by-Line Code Analysis (`vanilla_gan.ipynb`)

### 1. Data Processing Pipeline (`ImageProcessor`)
- **Dataset Class**: Reads face images from the `./img_align_celeba` directory and converts them to RGB.
- **Transformations**:
  - `CenterCrop(178)`: Crops the center face region from original $178 \times 218$ dimensions down to $178 \times 178$.
  - `Resize(64)`: Resizes face crops to $64 \times 64$ resolution.
  - `ToTensor()` & `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`: Scales pixel intensities to $[-1, 1]$ matching the Generator's `Tanh` activation.

### 2. Generator Network (Vanilla MLP Architecture)
```python
class Generator(nn.Module):
    def __init__(self, z_dim=100, img_channels=3):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 64 * 64 * img_channels),
            nn.Tanh()
        )
```
- **Inputs**: 100-dimensional continuous noise vector $z \sim \mathcal{N}(0, 1)$.
- **Architecture**: 4 Fully Connected (`nn.Linear`) layers scaling $100 \to 256 \to 512 \to 1024 \to 12,288$ ($64 \times 64 \times 3$).
- **Limitation**: Dense linear layers destroy 2D spatial locality. Without spatial receptive fields, the model averages pixel intensities across training samples, resulting in **blurry and fuzzy face outputs**.

### 3. Discriminator Network (Vanilla MLP Architecture)
```python
class Discriminator(nn.Module):
    def __init__(self, img_channels=3):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_channels * 64 * 64, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
```
- **Architecture**: Flattens $3 \times 64 \times 64$ images into 1D vectors and uses `LeakyReLU(0.2)` activations to compute real vs. fake probability output.
- **Limitation**: Cannot evaluate local spatial gradients or edge sharpess due to vector flattening.

---

## ⚡ Technical Solutions for Sharp Image Generation

To eliminate image blurriness and generate sharp facial features, the architecture is upgraded with the following improvements:

| Issue | Cause | Upgrade / Solution |
| :--- | :--- | :--- |
| **Blurry Facial Features** | Fully connected layers lose 2D spatial correlations. | Use **`nn.ConvTranspose2d`** upsampling layers to preserve spatial hierarchy and sharp edges. |
| **Gradient Instability** | Internal covariate shift during training. | Add **`nn.BatchNorm2d`** after each convolutional block. |
| **Discriminator Weakness** | Flattened 1D representation misses high-frequency details. | Use 2D spatial convolutions (**`nn.Conv2d`**) with `LeakyReLU(0.2)` in the Discriminator. |
| **Suboptimal Initialization** | Default linear initial weights lead to bad local minima. | Apply normal weight initialization: $\mathcal{N}(0, 0.02)$ for convolutional layers. |
| **Mode Collapse / Blur** | Standard BCE causes overconfident Discriminator predictions. | Implement **One-Sided Label Smoothing** ($0.9$ real target label). |

---

## 🖥️ Flask Web UI Features

The application includes an interactive Flask web interface with a modern glassmorphic dark theme:

- 🎲 **Real-Time Face Generation**: Instant synthesis of facial images from latent space vectors.
- 🔒 **Seed Locking & Morphing**: Lock random seeds or adjust latent space sliders for smooth facial feature interpolation.
- 📐 **Face Grid Generator**: Synthesize $2 \times 2$, $3 \times 3$, or $4 \times 4$ facial image grids.
- ⚖️ **Architecture Comparison**: Side-by-side visual comparison between Vanilla MLP GAN outputs and Deep Convolutional GAN outputs.
- 💾 **High-Res Export**: Download synthesized faces directly in PNG format.

---

## 🚀 Quick Start & Installation

### 1. Clone Repository
```bash
git clone https://github.com/NileshGale/GAN-Face-Generator.git
cd GAN-Face-Generator
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install torch torchvision flask pillow matplotlib numpy
```

### 3. Run the Flask Web Application
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

### 4. Run the Training Notebook
To explore or train models directly in Jupyter Notebook:
```bash
jupyter notebook vanilla_gan.ipynb
```

---

## 📁 Repository Structure

```
GAN-Face-Generator/
├── vanilla_gan.ipynb     # Original Vanilla GAN implementation & dataset loader
├── dcgan.py              # PyTorch Deep Convolutional GAN model definitions
├── app.py                # Flask Web Backend entry point & REST API routes
├── templates/
│   └── index.html        # Interactive Glassmorphic Dark UI template
├── static/
    ├── css/
    │   └── style.css     # UI styles & animations
    └── js/
        └── app.js        # Latent vector slider controls & AJAX handlers
├── .gitignore            # Git exclusion rules for datasets, PyTorch checkpoints, and cache
└── README.md             # Project documentation
```

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.

---

## 👤 Author
**Nilesh Gale**  
- GitHub: [@NileshGale](https://github.com/NileshGale)
