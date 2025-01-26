# M.A.I.D: Modular AI-based Imaging & Diagnostics

Welcome to the **M.A.I.D Wiki**! Here, you’ll find everything you need to install, configure, and use the toolkit for image preprocessing, data exploration, model training, and inference/evaluation. This single page is broken down into multiple sections for ease of navigation.

---

## Table of Contents

1. [Introduction & Disclaimer](#introduction--disclaimer)  
2. [Key Features](#key-features)  
3. [Installation & Setup](#installation--setup)  
4. [Basic Workflow Overview](#basic-workflow-overview)  
5. [Using Each Plugin](#using-each-plugin)  
   - [Preprocessing Plugin](#preprocessing-plugin)  
   - [Data Exploration Plugin](#data-exploration-plugin)  
   - [Training Plugin](#training-plugin)  
   - [Evaluation/Inference Plugin](#evaluationinference-plugin)  
6. [Advanced Usage](#advanced-usage)  
   - [Partial Freezing & Grad-CAM Explanations](#partial-freezing--grad-cam-explanations)  
   - [Optuna Hyperparameter Tuning](#optuna-hyperparameter-tuning)  
7. [FAQ & Troubleshooting](#faq--troubleshooting)  
8. [License](#license)  

---

## Introduction & Disclaimer

**M.A.I.D (Modular AI-based Imaging & Diagnostics)** is a PyQt5 graphical toolkit aiming to make image analysis, deep-learning model training, and advanced interpretability accessible—especially for biomedical researchers.

**Disclaimer**:  
This software is provided for research and educational purposes only. It is not approved for clinical or diagnostic use. All data privacy and regulatory compliance is the user’s responsibility.

---

## Key Features

- **Plugin Architecture (GUI-Based)**: Each core function (preprocessing, exploration, training, inference) is encapsulated in a plugin tab.  
- **Deep Learning & PyTorch Lightning**: Provides a variety of CNN backbones (ResNet, EfficientNet, etc.), plus advanced augmentations (MixUp, CutMix) and partial freezing.  
- **Data Exploration & Visualization**: Automatic bar charts of class distributions, sample image previews, logging.  
- **Interpretability Tools**: Grad-CAM, Grad-CAM++, SHAP, confusion matrices, classification reports, calibration curves, etc.  
- **Ease-of-Use & Customization**: Minimal coding required—everything is driven by a user interface with checkboxes and spinners, but the code is open for further extension.

---

## Installation & Setup

1. **Clone the Repository** (I am still setting this up, please compile it manually!)

   ```bash
   git clone https://github.com/your-username/m.a.i.d.git
   cd maid
   ```

2. **(Optional) Create a Virtual Environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # For Linux/Mac
   # or venv\Scripts\activate on Windows
   ```

3. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   - Make sure you have the correct PyTorch version for your CPU/GPU setup.  
   - Optional libraries:
     - `pytorch_optimizer` if you want LAMB optimizer support.
     - `shap` if you need SHAP interpretability.
     - `optuna` if you plan to do hyperparameter tuning.

4. **Launch M.A.I.D**

   ```bash
   python main.py
   ```
   This starts the GUI. You should see a window labeled "M.A.I.D" with multiple tabs (Preprocessing, Data Exploration, Training, Evaluation/Inference, etc.).

---

## Basic Workflow Overview

Although you can jump around tabs, a typical workflow often looks like:

1. **Preprocessing**: Clean or transform your images (bulk or single).  
2. **Data Exploration**: Verify your dataset structure, see class distributions, and confirm the images are loaded properly.  
3. **Training**: Configure the architecture and hyperparameters, then train your model. A best checkpoint is saved automatically.  
4. **Evaluation/Inference**: Load that checkpoint for single or batch predictions, generate Grad-CAM overlays, create classification reports, etc.

---

## Using Each Plugin

### Preprocessing Plugin

![image](https://github.com/user-attachments/assets/05e8c22e-b399-480c-a44f-605593495f71)

**Goal**: Prepares images (enhancement, thresholding, morphological ops, channel extraction) either as a single sample preview or in bulk.

1. **Single Image Preprocessing**  
   - **Browse Image**: Load one image for immediate preview.  
   - **Transform Selections (checkboxes/radio buttons)**:  
     - Grayscale, invert, thresholding (manual, adaptive, Otsu), morphological operations (erode, dilate, open, etc.), histogram equalization, CLAHE, channel extraction, red-channel enhancement, resizing, denoising, etc.  
   - **Apply**: Displays the processed result in a side-by-side Original vs Processed view.  
   - **Save Processed Image**: Lets you pick a location and file format.

2. **Bulk Preprocessing**  
   - **Input/Output Folders**: Recursively applies the same transformations to all images in Input, saving them to Output with a chosen format and optional suffix (e.g., `_processed`).  
   - **Progress & Log**: A progress bar updates as the pipeline processes each file.

3. **Channel Overlay**  
   - If you have separate `ch01` and `ch02` images, it can color them red/green respectively, combine them into a single overlay.  
   - Additional histogram equalization / CLAHE / normalization toggles can refine each channel before merging.

4. **Filter by Substring**  
   - Quickly copy only images whose filenames contain a certain substring (e.g., `ch01`) from Input to Output.

**Use Cases**:
- Quick thresholding to isolate cell features.
- Combining fluorescent channels into a single color-coded image.
- Correcting uneven illumination or contrast.

---

### Data Exploration Plugin

![image](https://github.com/user-attachments/assets/8ddcafcf-b887-4c92-bad6-1b40faee2f9d)

**Goal**: Provides an overview of your dataset’s folder structure, class distribution, and sample images.

1. **Data Folder**: Select the top-level folder with subfolders for each class (e.g., `data/ClassA`, `data/ClassB`).  
2. **Max Images/Class**: Limits how many sample images are shown in the preview gallery.  
3. **Analyze Dataset**:  
   - **Class Distribution Chart**: A bar plot of the number of images per subfolder.  
   - **Gallery**: A scrollable set of labels and sample thumbnails for each class.  
   - **Log**: Displays counts like “Class A: 100 images,” and notifies if a folder is empty.

This step is crucial to ensure:
- You have the correct subfolder structure and enough samples per class.
- There are no missing or misnamed subfolders.

---

### Training Plugin

![image](https://github.com/user-attachments/assets/db8090f3-631d-4fcd-86ac-c1981cf49dea)

**Goal**: Train a deep neural network with advanced options and minimal code from your side.

**Key Steps**:

1. **Dataset Folder**: The root directory of your labeled images.  
2. **Val Split & Test Split**: The plugin will shuffle your data and create splits.  
3. **Architecture**:  
   - E.g., `resnet18`, `resnet50`, `inception`, `mobilenet`, `convnext_tiny`, etc.  
   - Optionally enable *Use 299 for Inception* if you use the Inception model specifically needing 299×299.  
4. **Augmentations**:  
   - Brightness/Contrast, Hue/Sat, Gaussian noise, flipping, random rotation, random crop, elastic transform, grid/optical distortions.  
   - MixUp / CutMix with an alpha parameter for advanced data augmentation.  
5. **Hyperparameters**:  
   - LR (learning rate), momentum (for SGD), weight decay, optimizer (Adam, SGD, AdamW, LAMB).  
   - Scheduler: StepLR, ReduceLROnPlateau, CosineAnnealing, or none.  
   - Epochs & Batch Size.  
6. **Loss Functions & Regularization**:  
   - `cross_entropy`, `focal`, `bce`, or `bce_single_logit` if you’re doing binary classification.  
   - Dropout: Probability to drop neurons.  
   - Label Smoothing: Helps with overconfidence.  
   - Freeze Entire Backbone or partially freeze select layers (for advanced fine-tuning).  
7. **Early Stopping / Checkpoints**:  
   - By default, a `best-checkpoint.ckpt` is saved when validation improves.  
   - Early stopping uses `val_loss` or `val_acc`, with configurable patience.  
8. **LR Finder (optional)**:  
   - Suggests a better learning rate automatically.  
9. **Train**:  
   - A progress bar updates, logs appear in the text box.  
   - Once training finishes, a final test run is performed, giving you a confusion matrix, classification report, and an AUC-ROC if applicable.

**Tips**:
- If you see “CUDA out of memory,” reduce batch size or image resolution.  
- The plugin automatically logs essential metrics; you can also enable a TensorBoard logger.

---

### Evaluation/Inference Plugin

![image](https://github.com/user-attachments/assets/c95d79c8-f029-4bdc-b77b-71709770e51e)

**Goal**: Deploy or test your trained model on new data, visualize predictions, and analyze interpretability metrics.

1. **Checkpoint**: Load the `.ckpt` from the training phase.  
2. **Transform Customization**: Similar to training—resize, normalization, or advanced operations.  
3. **Single Image Inference**:  
   - **Browse** for an image and click **Run Inference**.  
   - Shows top-k predictions with confidence scores.  
   - **Grad-CAM++** check to generate a heatmap overlay for the predicted class (great for “where is the model looking?”).  
4. **Batch Inference**:  
   - **Input Folder**: Recursively processes all images.  
   - **(Optional) GT CSV**: If you have ground-truth labels in a CSV, the plugin can compute confusion matrix, classification report, ROC curves, PR curves, etc.  
   - **Batch Grad-CAM**: Generates a heatmap for each image.  
   - **Export CSV**: Summaries of predicted classes, plus a `misclassified.csv` if ground truth is known.  
5. **SHAP Analysis** (optional, if `shap` is installed):  
   - Enable SHAP to compute a summary plot for a subset of images, providing additional interpretability.

**Output includes**:
- Confusion Matrix (saved as text and PNG).  
- Classification Report (precision, recall, F1, support).  
- ROC/PR Curves & Calibration Curves if 2-class or multi-class scenario.  
- `metrics.json`: Machine-readable summary of all metrics.

---

## Advanced Usage

### Partial Freezing & Grad-CAM Explanations

1. **Partial Freezing**  
   - In the Training plugin, advanced checkboxes for `layer1`, `layer2`, etc. (ResNet) or `convnext_block0..3` let you freeze specific parts of the backbone.  
   - Typical usage: freeze early layers to preserve pre-trained features, fine-tune deeper layers.

2. **Grad-CAM / Grad-CAM++**  
   - Allows you to see which regions of the image the model focuses on.  
   - The Inference plugin has toggles to enable these overlays automatically, or you can do batch overlays for an entire folder.

### Optuna Hyperparameter Tuning

1. **What is Optuna?**  
   - A library for automated hyperparameter search. The plugin can vary LR, dropout, optimizer, etc. to find the best combo.  

2. **How to Use**  
   - In the Training plugin, set the number of trials (e.g., 5) and an optional timeout. Click **Tune with Optuna**.  
   - The plugin will sequentially run multiple training runs and pick the best final model.

3. **Best Practices**  
   - Consider using more trials if you have time.  
   - Typically, we recommend optimizing on validation metrics, not test.

---

## FAQ & Troubleshooting

1. **Why do I get a "CUDA Out of Memory" error?**  
   - Reduce batch size, lower image resolution, or freeze layers (less memory overhead).  
   - If you still see errors, use CPU mode or reduce some advanced augmentations.

2. **My confusion matrix is empty or does not make sense.**  
   - Verify the dataset folder structure and CSV file if used.  
   - Confirm the classes in your CSV match folder names, or that the plugin is reading the correct label format.

3. **Grad-CAM overlay is blank or uniform.**  
   - Ensure you selected the correct layer in the plugin if it offers layer selection.  
   - Try using a deeper layer or confirm your model architecture was loaded correctly.

4. **Low accuracy or instantly 100% accuracy?**  
   - Possibly a data leak or extremely small dataset. Check your train/val splits.  
   - Verify images are not the same across splits.

5. **Where are my logs and checkpoint?**  
   - By default, the plugin might place them in `lightning_logs/` or in the root folder as `best-checkpoint.ckpt`.  
   - If you used TensorBoard, logs are often in `tb_logs/`.

---

## License

MIT License

```
Copyright (c) 2025 [Tovar von Brandt]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

Thank you for using **M.A.I.D**! We hope this Wiki page helps you set up, explore, and maximize your deep-learning workflows. For questions, bug reports, or feature requests, please open an Issue on this repository.
