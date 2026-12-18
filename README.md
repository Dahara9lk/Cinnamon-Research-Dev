# Cinnamon-Research-Dev
Comparative evaluation of Explainable Multi-Task Lightweight CNNs for Ceylon Cinnamon (Cinnamomum verum) leaf disease and pest classification with severity estimation (0%–100%) and Grad-CAM/HiRes-CAM.



# Explainable Multi-Task Lightweight CNNs for Ceylon Cinnamon Leaf Disease, Pest Classification, and Severity Estimation

An edge-ready, explainable deep learning framework designed to simultaneously classify Ceylon Cinnamon (Cinnamomum verum) foliar diseases and insect pests while estimating continuous infection severity (0%–100%) on resource-constrained mobile devices.


# Overview

Existing plant pathology models for Ceylon Cinnamon typically rely on heavy neural networks unsuitable for offline rural smartphones or output single-task discrete labels without measuring infection severity. This repository implements a dual-head multi-task learning pipeline that shares a lightweight Convolutional Neural Network (CNN) backbone to deliver three simultaneous outputs from a single leaf image:
1. Disease & Pest Classification: Identifies 5 foliar categories (Healthy, Leaf Spot, Grey Blight, Leaf Gall, and Leaf Miner).
2. Severity Estimation (Regression): Quantifies the exact damaged leaf area percentage (0.0% – 100.0%) to guide stage-appropriate agronomic intervention.
3. Visual Explainability (XAI): Generates Grad-CAM and HiRes-CAM heatmaps confirming that compressed models attend to genuine pathological lesions rather than background noise.

[224x224 Leaf Image] ──► [Shared Lightweight CNN Backbone]
                                ├──► (Last Conv Layer) ──► [Grad-CAM / HiRes-CAM Heatmap]
                                └──► [Global Avg Pooling]
                                       ├──► [Classification Head (Softmax)] ──► Disease / Pest Class (5 Classes)
                                       └──► [Regression Head (Sigmoid)]     ──► Severity Score (0%–100%)



# Key Features

• Multi-Task Backbone Benchmarking: Comparative evaluation of MobileNetV3-Large, EfficientNet-B0, and ShuffleNetV2 trained under identical stratified splits (70% Train / 15% Val / 15% Test) and joint loss weighting (\(\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{cls}} + \lambda_2 \mathcal{L}_{\text{reg}}\)).
• Automated Severity Labeling: OpenCV color-space leaf-vs-lesion segmentation pipeline for generating continuous ground-truth damage ratios.
• XAI Faithfulness Analysis: Side-by-side comparison of Grad-CAM and HiRes-CAM attention maps across compressed models.
• Edge Deployment Ready: Exportable to ONNX / TensorFlow Lite for low-latency, offline mobile inference.


# Tech Stack

• Deep Learning: Python 3.10+, PyTorch, Torchvision, timm
• Image Processing & Augmentation: OpenCV (cv2), Albumentations, NumPy
• Explainable AI: pytorch-grad-cam (Grad-CAM, HiRes-CAM)
• Edge & Prototyping: ONNX Runtime, TensorFlow Lite, Streamlit / Flutter


├── data/                   # Dataset scripts, EXIF metadata stripper, and split manifests
├── preprocessing/          # OpenCV lesion segmentation & severity label generator
├── models/                 # Multi-task MobileNetV3, EfficientNet-B0, and ShuffleNetV2 definitions
├── training/               # Joint loss functions, training loops, and hyperparameter configs
├── xai/                    # Grad-CAM and HiRes-CAM visualization scripts
├── evaluation/             # Classification (Macro F1), Regression (MAE, RMSE, R²), & latency benchmarks
├── app/                    # Offline proof-of-concept diagnostic prototype
└── requirements.txt        # Project dependencies


# Dataset & Ethics

• Secondary Data: Baseline images sourced from the NSBM Green University Cinnamon Diseases Classification Dataset on Roboflow Universe (CC BY 4.0).
• Primary Data: Locally captured field photographs from Sri Lankan cinnamon estates with landowner consent and stripped EXIF/GPS metadata.
• Disclaimer: This software is developed for academic research and decision-support purposes and does not replace certified agronomic advice from the Sri Lanka Department of Export Agriculture.

