
---

# README TP4 — `unsupervised-learning-fashion-mnist`

Archivo: `README.md`

```markdown
# Unsupervised Learning on Fashion-MNIST

Dimensionality reduction and clustering on Fashion-MNIST using PCA, autoencoders, k-Means and Gaussian Mixture Models.

This project was developed as part of the Machine Learning and Deep Learning course in the Artificial Intelligence Engineering program at Universidad de San Andrés.

## Overview

The objective of this project is to explore unsupervised learning methods on image data.

The dataset consists of Fashion-MNIST images represented as 28x28 grayscale vectors. Labels were not used during training and were only used afterwards to interpret the quality and composition of the clusters.

The project compares linear and nonlinear dimensionality reduction methods and studies how the resulting latent representations affect clustering quality.

## Main Topics

- Exploratory Data Analysis
- Image preprocessing
- Stratified train/evaluation split
- PCA
- Autoencoder-based dimensionality reduction
- Latent space representations
- k-Means clustering
- Gaussian Mixture Models with diagonal covariance
- Silhouette Score
- Cluster size analysis
- Cluster purity analysis
- t-SNE visualization
- Comparison between PCA and autoencoder representations

## Main Results

- PCA reduced the original 784-dimensional input to 135 components while preserving approximately 90% of the variance.
- A deterministic autoencoder was trained using the same latent dimension for comparison.
- The best non-degenerate clustering result was obtained using k-Means on the autoencoder latent space with K = 6.
- The selected model achieved an approximate Silhouette Score of 0.2146 and global purity of 0.44.
- Visually distinctive classes such as pants and footwear were separated more clearly than visually similar upper-body clothing classes.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- PyTorch
- Jupyter Notebook

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── unsupervised_learning_fashion_mnist.ipynb
├── reports/
│   └── unsupervised_learning_report.pdf
└── src/
    ├── pca.py
    ├── autoencoder.py
    ├── clustering.py
    ├── metrics.py
    └── visualization.py

Data Availability

The datasets used in this project are not included in the repository due to course distribution restrictions.

The notebook is provided with executed outputs so the full workflow, experiments, visualizations and results can be reviewed without rerunning the entire project.

To run the project locally, place the required dataset files inside the data/ directory following the paths expected by the notebook.

Notes

This project compares PCA and autoencoder-based latent representations for clustering. The labels were only used for interpretation after clustering and not during model training.

The results show that unsupervised methods can capture meaningful visual structure, but do not necessarily recover the original class labels when categories have overlapping visual features.

Key Learnings
How PCA can be used to reduce image dimensionality while preserving variance
How autoencoders can learn nonlinear latent representations
Why clustering results may not match original class labels
How to evaluate clusters using both internal metrics and label-based interpretation
How t-SNE can help visualize latent structure in high-dimensional data