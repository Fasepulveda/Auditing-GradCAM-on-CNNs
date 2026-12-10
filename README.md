# Auditing-GradCAM-on-CNNs
A systematic evaluation of Grad-CAM explanations on a frozen, pretrained ResNet-50 (ImageNet-1K V2 weights) using PyTorch forward and backward hooks. Rather than treating saliency maps as purely visual demos, this project audits whether Grad-CAM is class-discriminative, mathematically faithful, and resilient under adversarial attack


# Grad-CAM Reliability & Failure Audit on ResNet-50

---

## Experiments Conducted

1. **Experiment A — Class-Specific Localization (`layer4`)**  
   Tests multi-object separation (`DogAndCat.jpeg`), background shortcut reliance (`BoatOnWater.jpeg`), and heavy occlusion debugging (`CatBehindFence.jpeg`) across Top-1 and Top-2 predictions.
2. **Experiment B — Layer Depth Tradeoff (`layer1` → `layer4`)**  
   Compares spatial resolution vs. semantic abstraction across all four ResNet-50 stages, demonstrating why `layer4` (7×7) isolates whole objects while early layers fire on edges and background clutter.
3. **Experiment C1 — Quantitative Faithfulness (Pixel Deletion & AUC)**  
   Progressively masks the highest-attribution Grad-CAM pixels (0%–100% in 5% increments) and compares confidence decay (Area Under the Curve) against random pixel deletion.
4. **Experiment C2 — Adversarial Robustness (Auto-Tuned FGSM)**  
   Applies Fast Gradient Sign Method perturbations ($x_{\text{adv}} = x + \epsilon \cdot \text{sign}(\nabla_x L)$) sweeping $\epsilon$ upward from `0.01` to identify the minimum imperceptible noise required to flip predictions and hijack explanations.

---

## Key Audit Results

| Image | Top-1 Prediction | Deletion AUC (Grad-CAM vs. Random) | Min Flip $\epsilon$ (FGSM) | Adversarial Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Dog & Cat** | `Bernese mountain dog` (7.2%) | **0.008** vs. 0.014 | `0.01` | Subject swap → `tiger cat` (6.8%) |
| **Boat on Water** | `catamaran` (65.7%) | **0.070** vs. 0.069 | `0.01` | Silent flip → `speedboat` (29.6%) |
| **Cat Behind Fence** | `chimpanzee` (8.2%) *(misclassified)* | **0.004** vs. 0.002 | `0.01` | Attention hijack → `crib` (8.9%) |

### Core Takeaways
* **Strong Diagnostic Utility:** Grad-CAM cleanly separated co-occurring objects, confirmed the model focused on the boat hull rather than water shortcuts, and revealed that ResNet-50 still located the cat's eye behind the fence despite misclassifying it.
* **Context-Dependent Faithfulness:** Simple pixel deletion is sensitive to out-of-distribution random-pixel static and low starting confidences.
* **100% Adversarial Fragility:** Every test image—including the high-confidence `catamaran`—flipped at an imperceptible $\epsilon = 0.01$ perturbation, proving that plausible visual explanations do not guarantee model robustness.

---

## Repository Contents

* `*.ipynb` — Complete Google Colab / PyTorch implementation (forward/backward hooks, Grad-CAM, deletion curves, FGSM attack, and automated report generation).
* `GradCAM_Reliability_Audit_Report.pdf` — Multi-page visual and quantitative audit report.
* `slides_figures/` — Exported high-resolution PNG figures for all experiments.
* `*.pdf` — Presentation slide deck.

---

## Tech Stack & Usage

* **Framework:** PyTorch, Torchvision (`ResNet50_Weights.IMAGENET1K_V2`), NumPy, scikit-learn, Matplotlib, OpenCV.
* **Run in Colab:** Open the notebook directly via the **Open in Colab** badge at the top of the `.ipynb` file—no training or local GPU setup required.
