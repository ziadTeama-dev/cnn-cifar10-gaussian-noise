# 🖼️ CIFAR-10 Image Classification using CNN (PyTorch)

A deep learning project that implements a Convolutional Neural Network (CNN) from scratch using **PyTorch** to classify images from the **CIFAR-10** dataset.

The project explores the impact of **Gaussian Noise** as a regularization technique by comparing training with and without noise injection while using the same CNN architecture.

---

# 📌 Project Highlights

- Custom CNN architecture built with PyTorch
- Data Augmentation
- Gaussian Noise Injection (optional)
- Batch Normalization
- Dropout Regularization
- AdamW Optimizer
- ReduceLROnPlateau Learning Rate Scheduler
- Gradient Clipping
- TensorBoard Logging
- GPU Support

---

# 📂 Dataset

The model is trained on the **CIFAR-10** dataset.

### Dataset Statistics

| Split | Images |
|--------|--------:|
| Training | 50,000 |
| Testing | 10,000 |

### Classes

- ✈️ Airplane
- 🚗 Automobile
- 🐦 Bird
- 🐱 Cat
- 🦌 Deer
- 🐶 Dog
- 🐸 Frog
- 🐴 Horse
- 🚢 Ship
- 🚚 Truck

---

# 🏗️ Model Architecture

```
Input (3 × 32 × 32)

│

Conv2D (3 → 32)
ReLU
MaxPool
BatchNorm
Dropout

│

Conv2D (32 → 64)
ReLU
MaxPool
BatchNorm
Dropout

│

Conv2D (64 → 128)
ReLU
MaxPool
BatchNorm
Dropout

│

Flatten

│

LazyLinear → 512
BatchNorm
Dropout
ReLU

│

Linear → 10 Classes
```

---

# 🎨 Data Augmentation

The following augmentations are applied during training:

- Random Crop
- Random Horizontal Flip
- Random Grayscale
- Random Erasing
- Image Normalization

---

# 🌫 Gaussian Noise Injection

During training, Gaussian Noise is randomly applied to approximately **50% of the batches**.

Each image receives a randomly sampled noise strength, allowing the network to become more robust against noisy or slightly corrupted inputs.

---

# ⚙️ Training Configuration

| Hyperparameter | Value |
|---------------|------:|
| Optimizer | AdamW |
| Learning Rate | 1e-3 |
| Scheduler | ReduceLROnPlateau |
| Weight Decay | 1e-4 |
| Loss Function | CrossEntropyLoss |
| Epochs | 20 |
| Batch Size | 64 |

Additional techniques:

- Batch Normalization
- Dropout
- Gradient Clipping
- TensorBoard Monitoring

---

# 📊 Experiments

Two experiments were performed using the same CNN architecture.

| Configuration | Best Test Accuracy | Generalization |
|---------------|------------------:|---------------|
| Without Gaussian Noise | **84%** | Slight Overfitting |
| With Gaussian Noise | **84%** | Excellent |

---

## Without Gaussian Noise

The model achieved a best **84%** test accuracy.

Although the overall performance was strong, the model showed a slight tendency to overfit near the end of training, where the training accuracy became consistently higher than the testing accuracy.

---

## With Gaussian Noise

The model achieved the same best **84%** test accuracy.

However, the training behavior was noticeably different.

Observations:

- No noticeable overfitting.
- The difference between **Training Accuracy** and **Test Accuracy** remained around **2%** **Test Accuracy** was higher.
- During most of the training process, the **Test Accuracy was slightly higher than the Training Accuracy even at the end of the training**, indicating improved generalization.
- Gaussian Noise acted as an effective regularization technique without sacrificing classification performance.

---
# Tensorboard (orange the without guasian & blue with Guassion)
### Test Accuracy
![Tensorboard](images/tensorboard/avg_test_accuracy.png)
--
### train Accuracy
![Tensorboard](images/tensorboard/avg_train_accuracy.png)
---
# Some result
![result](images/test/test_image.png)
-
![result](images/test/test_image.png)
---
# 📈 TensorBoard

Training metrics are logged using TensorBoard.

Tracked metrics include:

- Training Loss
- Average Loss
- Training Accuracy
- Test Accuracy
- Learning Rate

Launch TensorBoard with:

```bash
tensorboard --logdir Logs
```

---

# 🚀 Running the Notebook

Open the notebook using:

- Jupyter Notebook
- JupyterLab
- Google Colab

Run the notebook cells sequentially to:

1. Download the dataset.
2. Train the CNN.
3. Monitor training using TensorBoard.
4. Evaluate the trained model.
5. Save the trained weights.

---

# 💾 Saving the Model

```python
torch.save(model.state_dict(), "cifar_model_2.pth")
```

---

# 📦 Requirements

```
torch
torchvision
matplotlib
tensorboard
tqdm
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 📌 Future Improvements

- ResNet implementation
- DenseNet implementation
- MixUp augmentation
- CutMix augmentation
- Label Smoothing
- Cosine Annealing Scheduler
- Test-Time Augmentation (TTA)

---

# 📝 Conclusion

This project demonstrates that a relatively lightweight CNN can achieve **84% test accuracy** on the CIFAR-10 dataset.

While both training configurations reached the same peak accuracy, introducing **Gaussian Noise** significantly improved the model's generalization. Unlike the baseline model, which exhibited slight overfitting, the Gaussian Noise model maintained a stable gap of approximately **2%** between training and testing accuracy. During most of the training process, the **test accuracy slightly exceeded the training accuracy**, highlighting the effectiveness of Gaussian Noise as a regularization technique.

Overall, the experiments show that Gaussian Noise can improve model robustness without reducing classification performance.