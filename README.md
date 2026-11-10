# CIFAR-10 Image Classification with PyTorch

## Overview

This project implements a Convolutional Neural Network (CNN) using **PyTorch** to classify images from the CIFAR-10 dataset into 10 different categories.

The objective is to build an image classification model capable of recognizing objects in low-resolution (32×32) RGB images while exploring deep learning techniques for improving model performance, training stability, and generalization.

The final model achieves approximately **84% classification accuracy on the test dataset**, demonstrating the effectiveness of a relatively lightweight CNN architecture combined with appropriate regularization and training optimization techniques.

## Dataset

The project uses the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html), which contains 60,000 color images distributed across 10 classes.

- 50,000 training images.
- 10,000 test images.
- Image dimensions: 32 × 32 pixels.
- Color channels: RGB (3 channels).
- Number of classes: 10.

### Classification categories

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## Model Architecture

The classifier is built using a custom CNN architecture consisting of four convolutional layers, three max-pooling operations, and two fully connected layers.

### Architecture overview

| Layer | Configuration | Output dimensions |
|---|---|---|
| Input | RGB image | 3 × 32 × 32 |
| Conv1 | 3 → 32 channels, 3×3 | 32 × 32 × 32 |
| Conv2 + BatchNorm + ReLU | 32 → 64 channels, 3×3 | 64 × 32 × 32 |
| MaxPool1 | 2×2 | 64 × 16 × 16 |
| Conv3 + BatchNorm + ReLU | 64 → 128 channels, 3×3 | 128 × 16 × 16 |
| MaxPool2 | 2×2 | 128 × 8 × 8 |
| Conv4 + BatchNorm + ReLU | 128 → 256 channels, 3×3 | 256 × 8 × 8 |
| MaxPool3 | 2×2 | 256 × 4 × 4 |
| Flatten | 256 × 4 × 4 | 4,096 |
| Fully Connected + BatchNorm + ReLU | 4,096 → 64 | 64 |
| Dropout | 30% | 64 |
| Output | 64 → 10 | 10 |

### Architectural decisions

- **Convolutional layers:** Extract progressively more complex visual features from input images.
- **Max pooling:** Reduces spatial dimensions while retaining important features.
- **Batch normalization:** Stabilizes activations and helps improve training convergence.
- **ReLU activation:** Introduces non-linearity into the network.
- **Dropout (30%):** Reduces overfitting by randomly deactivating neurons during training.
- **Fully connected output layer:** Produces 10 class logits, one for each CIFAR-10 category.

The model uses `CrossEntropyLoss`, which combines log-softmax and negative log-likelihood loss. Consequently, the network outputs raw logits without applying softmax explicitly.

## Training Strategy

The model is trained using PyTorch with the Adam optimizer and an initial learning rate of 0.001.

Several techniques are incorporated into the training pipeline to improve convergence and generalization.

### Optimization and regularization

| Technique | Configuration | Purpose |
|---|---|---|
| Optimizer | Adam | Adaptive gradient-based optimization |
| Initial learning rate | 0.001 | Controls parameter update magnitude |
| Learning rate scheduler | StepLR | Reduces learning rate during training |
| Learning rate decay factor | 0.1 | Multiplies learning rate by 0.1 at each decay step |
| Gradient clipping | Maximum norm = 1.0 | Prevents excessively large gradients |
| Batch normalization | 2D and 1D | Stabilizes activations |
| Dropout | 30% | Reduces overfitting |
| Early stopping | Validation loss, patience = 5 | Stops training when validation performance stops improving |
| Random seed | 42 | Improves reproducibility |

### Data augmentation

Data augmentation is applied during training to increase dataset diversity and improve the model's ability to generalize to unseen images.

### Training monitoring

The training pipeline tracks the following metrics after every epoch:

- Training loss
- Validation loss
- Training accuracy
- Validation accuracy

The model checkpoint is saved whenever validation loss improves, allowing the best-performing weights to be preserved.

## Results

<details>
<summary>Model performance</summary>

| Metric | Result |
|---|---:|
| Test accuracy | ~84% |
| Number of classes | 10 |
| Input image dimensions | 32 × 32 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |

</details>

An accuracy of approximately 84% demonstrates that the custom CNN can learn meaningful visual representations and distinguish between the CIFAR-10 categories with reasonably strong performance.

Further improvements could be explored through:

- Deeper CNN architectures.
- Residual connections (ResNet).
- More advanced data augmentation strategies.
- Hyperparameter optimization.
- Transfer learning using pretrained computer vision models.

## Technologies and Libraries

- **Python**
- **PyTorch** – Neural network implementation and training.
- **Torchvision** – Dataset loading and image transformations.
- **NumPy** – Numerical operations.
- **Pandas** – Training metrics analysis.
- **Matplotlib** – Loss and accuracy visualization.
- **Jupyter Notebook** – Experimentation and model development.

## Getting Started

### Prerequisites

- Python 3.9+
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

### Installation

Clone the repository:

```bash
git clone https://github.com/amiralserge/cifar10-image-classifier.git
cd cifar10-image-classifier
```

Install the dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute the cells to load the dataset, train the model, and evaluate its performance.

## Project Structure

```text
cifar10-image-classifier/
│
├── CIFAR-10_Image_Classifier.ipynb
├── README.md
└── net.weights.checkpoint
```

*The project structure can be adjusted as the implementation evolves.*

## Key Learnings

This project provided practical experience with:

- Designing and implementing CNN architectures using PyTorch.
- Understanding convolution, pooling, and feature extraction.
- Applying batch normalization and dropout.
- Optimizing neural network training with Adam.
- Implementing learning rate scheduling and early stopping.
- Preventing exploding gradients through gradient clipping.
- Applying data augmentation to improve generalization.
- Monitoring training and validation metrics to evaluate model performance.

## References

- [CIFAR-10 Dataset – University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)