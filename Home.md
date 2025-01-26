# M.A.I.D: Modular AI-based Imaging & Diagnostics

**Welcome to the M.A.I.D Wiki!** This page will guide you through installing, configuring, and using the toolkit for image **preprocessing**, **data exploration**, **model training**, and **inference/evaluation**.

> **Disclaimer**  
> This software is provided for **research and educational purposes only**. It is **not** approved for clinical or diagnostic use. All data privacy and regulatory compliance is the **user’s responsibility**.

---

## Table of Contents
1. [Introduction](#introduction)
2. [Key Features](#key-features)
3. [Installation & Setup](#installation--setup)
4. [Basic Workflow](#basic-workflow)
5. [Plugin-by-Plugin Usage](#plugin-by-plugin-usage)
   - [Preprocessing Plugin](#preprocessing-plugin)
   - [Data Exploration Plugin](#data-exploration-plugin)
   - [Training Plugin](#training-plugin)
   - [Evaluation/Inference Plugin](#evaluationinference-plugin)
6. [Advanced Usage](#advanced-usage)
   - [Partial Freezing & Grad-CAM](#partial-freezing--grad-cam)
   - [Optuna Hyperparameter Tuning](#optuna-hyperparameter-tuning)
7. [FAQ & Troubleshooting](#faq--troubleshooting)
8. [License](#license)

---

## Introduction
**M.A.I.D (Modular AI-based Imaging & Diagnostics)** is a **PyQt5**-powered GUI toolkit that simplifies:
- Image preprocessing (e.g., thresholding, morphological ops, overlays)
- Dataset exploration and visualization
- Convolutional neural network (CNN) training with PyTorch Lightning
- Evaluation, inference, and interpretability (Grad-CAM, SHAP, etc.)

> **Note:** M.A.I.D is *not* intended for clinical or diagnostic use.

---

## Key Features

- **GUI Plugin Architecture**: Each stage of the workflow is in its own plugin/tab.
- **Deep Learning (PyTorch Lightning)**: Preconfigured with standard backbones like ResNet, EfficientNet, Inception, etc.
- **Data Exploration**: Quick bar charts of class distributions, sample galleries.
- **Interpretability**: Grad-CAM/Grad-CAM++, SHAP, confusion matrix, classification report.
- **User-Friendly**: Checkboxes and numeric inputs, minimal coding required (but the code is extensible).

---

## Installation & Setup

1. **Clone the Repository**

   ```bash
   git clone https://github.com/<your-username>/maid.git
   cd maid
