ECG Image Classification Using a Custom CNN

This repository contains the implementation of a custom two-dimensional Convolutional Neural Network (CNN) for automated classification of electrocardiogram (ECG) images. The model classifies ECG images into three categories: Normal Person, Abnormal Heartbeat, and History of Myocardial Infarction (MI).

Project Overview

Early detection of cardiac abnormalities plays a crucial role in reducing cardiovascular morbidity and mortality. This project explores an image-based deep learning approach using a lightweight custom CNN, designed specifically to handle small datasets while avoiding class bias observed in pre-trained architectures.
Dataset Structure

The dataset should be organized as follows:

ECG Dataset
- Abnormal Heartbeat
- History of MI
- Normal Person


Each folder contains grayscale ECG images resized to 128×128 pixels.

Model Architecture

Custom CNN with 3 convolutional blocks

Batch Normalization and Max Pooling

Fully connected layers with L2 regularization

Dropout for overfitting prevention

Softmax output for multi-class classification

Training Strategy

Data augmentation (rotation, shifting, zoom)

Class-weighted categorical cross-entropy

Label smoothing

Adam optimizer with learning rate scheduling

Early stopping to prevent overfitting

Results

The model achieved:

Overall accuracy: ~61%

High recall for Abnormal Heartbeat and Normal ECG classes

Balanced learning without class collapse

Classification of History of MI remains challenging due to ECG morphological overlap.

Requirements

Python 3.9+

TensorFlow

NumPy

Matplotlib

Scikit-learn

Seaborn

Install dependencies using:

pip install tensorflow numpy matplotlib scikit-learn seaborn

How to Run
python ecg_custom_cnn.py


Authors: Elfaz. A, Samuel. N & Zemen. Y
