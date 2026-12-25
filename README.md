# Diffusion Models in the Browser: Faces and Digits

[![Live demo](https://img.shields.io/badge/Live_demo-open-D3A40E.svg)](https://raj-neelam.github.io/Image-Generation-Using-Diffution-model/)
[![DDPM paper](https://img.shields.io/badge/arXiv-2006.11239-B31B1B.svg)](https://arxiv.org/abs/2006.11239)
[![DPM-Solver++ paper](https://img.shields.io/badge/arXiv-2211.01095-B31B1B.svg)](https://arxiv.org/abs/2211.01095)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Two **Denoising Diffusion Probabilistic Models (DDPM)** written and trained from scratch in PyTorch, exported to **ONNX**, and running entirely in your browser. One makes 128 × 128 faces, the other makes the handwritten digit you ask for. Both start from pure random noise.

### **[Try it now](https://raj-neelam.github.io/Image-Generation-Using-Diffution-model/)**

There is nothing to install and no server behind it. The page downloads the model once and runs it on your own device.

![Generating faces and digits in the web app](./data/demo.gif)

---

## Denoising Diffusion in Action

Training adds noise to images step by step until only noise is left (the forward process). The network learns to predict that noise, so it can be removed again, one step at a time (the reverse process).

Here six faces appear in 14 steps. The top row is the image being denoised, and the bottom row is what the network thinks the finished image will be:

![Six faces being denoised in 14 steps](./data/faces_denoising.gif)

The original 1000-step process, from $t = 1000$ down to $t = 0$:

| Male face | Female face | Digit `3` | Digit `5` |
| :---: | :---: | :---: | :---: |
| <img src="./data/Male.gif" alt="Generating a male face" width="200"> | <img src="./data/Female.gif" alt="Generating a female face" width="200"> | <img src="./data/3_output.gif" alt="Generating the digit 3" width="200"> | <img src="./data/5_output.gif" alt="Generating the digit 5" width="200"> |

### Generated faces

32 consecutive results at 25 steps, not hand-picked:

![Grid of 32 generated faces](./data/faces_grid.png)

### Generated digits

10 samples for each digit from 0 to 9:

![10x10 grid of generated digits](./data/grid.png)

---

## From 15 Minutes to 13 Seconds per Face

The first version of the page called the network 1000 times for every face. On a 4-core test machine without a graphics card that took about 15 minutes. The same trained weights now need about 13 seconds there at the default setting, with no retraining.

| | First version | Now |
| :--- | :--- | :--- |
| **Network calls per image** | 1000 | 25 by default |
| **Sampler** | DDPM | DPM-Solver++ (2M, stochastic) |
| **Face model download** | 95 MB | 24 MB |
| **Runs on** | One processor thread | Graphics card (WebGPU), or several processor threads |

- **Fewer, larger steps.** DPM-Solver++ corrects each step with the prediction from the previous one, so it can move much further at a time.
- **No time spent on pure noise.** After the first call, the sampler skips the timesteps where the image is still almost only noise, and spends its calls where the face takes shape.
- **8-bit weights.** The face weights are stored as 8-bit integers and turned back into 32-bit floats when the model loads. The output of the network changes by about 0.2%. Fewer than 8 bits visibly changed the faces, so it stops there.

### How many steps are enough?

The page offers these choices, with 25 as the default. The times are for one face on the same test machine; the page shows the expected time on yours.

| Choice | Steps | Time | How the steps are picked |
| :--- | :---: | :---: | :--- |
| Quick | 6 | 3 s | Early noise skipped |
| Standard | 14 | 7 s | Early noise skipped |
| **Balanced** | **25** | **13 s** | Early noise skipped |
| Careful | 50 | 26 s | Early noise skipped |
| Fine | 100 | 51 s | Early noise skipped |
| Long | 250 | 2 min | Every 4th timestep |
| Very long | 500 | 4 min | Every 2nd timestep |
| Original | 1000 | 9 min | The original DDPM loop |

Each column starts from the same noise:

![The same seeds with 250, 100, 25, 14, 6, 5, 4 and 3 steps](./data/steps_compare.png)

More steps give a *different* face, not a clearly better one. In a comparison with real training faces, nothing from 14 to 500 steps stood out. Quality starts to slip at 5 steps, is clearly worse at 4, and breaks at 3. The long runs are there to show the original process.

---

## Model Architecture

Both models are **U-Nets with self-attention** that take a noisy image and the timestep $t$, and predict the noise.

| | Digits | Faces |
| :--- | :--- | :--- |
| **Output** | 28 × 28, grayscale | 128 × 128, colour |
| **Condition** | Timestep and digit (0 to 9) | Timestep |
| **Parameters** | 3.2 million | 23.5 million |
| **Channels** | 64, 128, 256 | 64, 128, 256, 512 |
| **Self-attention** | Bottleneck | 32 × 32, 16 × 16 and bottleneck |
| **Noise schedule** | Linear, 1000 steps | Linear, 1000 steps |
| **Training data** | MNIST | 4,630 AI-generated faces |
| **Epochs** | 100 | 150 |

The digit model:

![Model Architecture](./data/architecture.png)

### Key Architectural Features
- **Encoder:** Downsamples the image features using 2D convolutions, max-pooling, and Group Normalization.
- **Bottleneck with Self-Attention:** A multi-head self-attention layer helps capture global context and relationships across pixels.
- **Conditioning Injection:** In the digit model, timestep and class label embeddings (via `nn.Embedding`) are summed, projected to match the bottleneck channels, and added there. In the face model, the timestep embedding is added inside every residual block.
- **Decoder:** Upsamples the features back to the image size using ConvTranspose2d.
- **Skip Connections:** Connects the encoder feature maps directly to the decoder to preserve fine-grained spatial details.

---

## How the Web App Works

```mermaid
flowchart LR
    A[PyTorch checkpoint] -->|onxx_converter| B[ONNX model]
    B -->|optimize_onnx| C[Small ONNX model]
    C --> D[ONNX Runtime Web<br/>in a background worker]
    D -->|WebGPU| E[Graphics card]
    D -->|WebAssembly| F[Processor]
```

It is a plain static site, so GitHub Pages can host it as it is: **Settings → Pages → Deploy from a branch → main, / (root)**. ONNX Runtime Web is included in the repository, so the page does not depend on any other site.

---

## File Directory Structure

| File / Folder | Description |
| :--- | :--- |
| **`index.html`** | The web app. |
| **`frontend/`** | Its styles, font and scripts: |
| ├── **`js/sampler.js`** | The sampling maths: the original DDPM loop and the fast sampler. |
| ├── **`js/engine.worker.js`** | Loads the ONNX models and runs them in the background. |
| ├── **`js/app.js`** | Page logic. |
| ├── **`vendor/onnxruntime/`** | ONNX Runtime Web 1.31.1. |
| └── **`build_offline.py`** | Optional: lets `index.html` open by double-click. |
| **`coi-serviceworker.js`** | Lets the browser use several processor threads when there is no usable graphics card. |
| **`ddpm_script.py`** | Training script for digits. Downloads MNIST and saves checkpoints. |
| **`ddpm_face_script.py`** | Training script for faces. |
| **`image_noise.ipynb`** | Notebook with visualizations of the forward and reverse noise processes. |
| **`Model_architecture/`** | The networks: |
| ├── **`DDPM_unet_face.py`** | U-Net with residual blocks and attention, for faces. |
| ├── **`DDPM_unnet_attntion.py`** | U-Net with self-attention at the bottleneck, for digits. |
| ├── **`DDPM_unet.py`** | Standard U-Net without attention. |
| └── **`DDPM_cnn.py`** | Simple CNN. |
| **`Models/`** | Checkpoints and exported models: |
| ├── **`onxx_converter.py`**, **`onxx_converter_face.py`** | Export a checkpoint to ONNX and write its noise schedule. |
| ├── **`optimize_onnx.py`** | Makes the small copies that the web app loads. |
| ├── **`ddpm_mnist.onnx`**, **`ddpm_face.onnx`** | The full exports. |
| ├── **`ddpm_mnist_fp16.onnx`**, **`ddpm_face_int8.onnx`** | The small copies. |
| └── **`noise_schedule.json`**, **`face_noise_schedule.json`** | Pre-computed linear noise schedules. |
| **`data/`** | Datasets and the images in this README. |

---

## Train Your Own

### 1. Train
```bash
python ddpm_script.py        # digits, downloads MNIST by itself
python ddpm_face_script.py   # faces
```
For faces, first download the [Human Faces Dataset](https://www.kaggle.com/datasets/kaustubhdhote/human-faces-dataset) into `data/Human-Faces-Dataset/`. Both scripts save a checkpoint in `Models/` after each epoch.

### 2. Export to ONNX
Set the checkpoint path at the top of the face converter, or inside `export()` in the digit converter, then run from the project root:
```bash
python -m Models.onxx_converter
python -m Models.onxx_converter_face
```
Each one writes an `.onnx` file and a schedule `.json` in the root folder. Move them into `Models/`.

### 3. Make the small copies
```bash
pip install onnx onnxruntime numpy
python Models/optimize_onnx.py
```
Push the result, and the page uses the new models.

### Opening the page without a server
Browsers do not let a page opened by double-click read its own model files. To allow it on your computer, run this once, then double-click `index.html`:
```bash
python frontend/build_offline.py
```

---

## References
- Ho, Jain, Abbeel: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020
- Lu et al.: [DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models](https://arxiv.org/abs/2211.01095), 2022
