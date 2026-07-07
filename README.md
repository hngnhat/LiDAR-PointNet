# 3D Semantic Segmentation for LiDAR Using DBSCAN and PointNet

## Overview
This repository contains the core pipeline for an end-to-end 3D semantic segmentation system designed for Advanced Driver Assistance Systems (ADAS). 
By integrating a novel **Dual-Strategy Object-Aware Clustering** method (via DBSCAN) with the **PointNet** deep learning architecture, this system effectively mitigates object fragmentation and addresses severe class imbalance in raw LiDAR point clouds (e.g., SemanticKITTI).

## Key Features
* **Density-Aware Preprocessing:** Uses the DBSCAN algorithm to extract complete object instances (cars, pedestrians) rather than random grid fragments, ensuring the neural network learns global geometric features.
* **Point Budgeting Strategy:** Allocates a strict 30/70 ratio between object points and background context to provide a robust spatial representation.
* **Class-Imbalance Handling:** Implements Focal Loss and adaptive class weighting to significantly improve the recognition of rare, critical classes.
* **Orthogonal Regularization:** Stabilizes the feature transformation matrices (T-Nets) during the training phase.

## Repository Structure
* `kitti_loader_clustered.py`: The core data preprocessing module containing the DBSCAN clustering and Dual-Strategy Block Generation algorithm.
* `pointnet_train.py`: The PointNet neural network architecture, custom loss functions, and the complete training loop.
* `infer.py`: The inference script for processing raw `.bin` LiDAR data and outputting semantic label predictions.
* `evaluate_semantics.py`: The validation tool used to calculate mIoU and per-class accuracy.
* `compare.py`: A visualization script comparing traditional grid-based sampling versus the proposed object-aware clustering method.
* `visualize1.py`: A comprehensive 3-window 3D visualization tool (Raw Data / Ground Truth / Prediction).

## Evaluation & Results
This model was evaluated using the standard SemanticKITTI validation framework. 
The integration of DBSCAN preprocessing significantly boosts the mean Intersection over Union (mIoU). 
Specifically, it demonstrates superior accuracy in detecting rare, critical objects such as vehicles and pedestrians when compared to standard grid-based preprocessing baselines.
