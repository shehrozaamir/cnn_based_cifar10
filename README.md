# CIFAR-10 Vision AI

A CNN-based image classifier trained on CIFAR-10 with TensorFlow/Keras, served through a **FastAPI** backend and an interactive web UI for real-time predictions.

The project also compares three model families on the same data: **Perceptron vs ANN vs CNN**, to show why convolutional layers matter for images.

**CNN test accuracy: ~65.8%** (random guess = 10%)

---

## Features

- Upload any image and get the predicted class with a confidence score
- Softmax probability distribution across all 10 classes
- Shows the 32x32 pixelated tensor the model actually sees
- Side-by-side comparison of Perceptron, ANN and CNN
- Training/validation accuracy and loss plots

## Dataset

[CIFAR-10](https://www.kaggle.com/datasets/ayush1220/cifar10): 60,000 colour images (32x32x3 RGB) in 10 classes:

`airplane` `automobile` `bird` `cat` `deer` `dog` `frog` `horse` `ship` `truck`

> The dataset is **not included** in this repo because of its size.

## Results

| Model | Test Accuracy |
|---|---|
| Perceptron (single Dense layer) | ~33% |
| ANN (Dense 128 -> 64 -> 10) | ~XX% |
| **CNN (2x Conv2D + MaxPooling + Dropout)** | **~65.8%** |

Perceptron and ANN flatten the image into 3072 numbers and lose spatial structure (edges, shapes, textures). The CNN keeps that structure, so it performs clearly better.

## CNN Architecture

```
Rescaling(1/255)
Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)
Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
Flatten
Dense(128, ReLU) -> Dropout(0.5)
Dense(10, Softmax)
```

Optimizer: Adam, Loss: categorical cross-entropy, Epochs: 5, Batch size: 32

## Tech Stack

Python, TensorFlow/Keras, NumPy, Matplotlib, scikit-learn, FastAPI, Uvicorn, Pillow, HTML/CSS/JS

## Run the App (no dataset needed)

```bash
git clone https://github.com/shehrozaamir/cnn_based_cifar10.git
cd cnn_based_cifar10
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser and upload an image.
API docs are available at `http://127.0.0.1:8000/docs`.

The app only needs the trained model (`cnn_cifar10.keras`) and `class_names.pkl`, both included in the repo.

## Retrain the Model

1. Download the dataset from Kaggle (link above).
2. Arrange it as:
   ```
   train/
     airplane/ automobile/ bird/ ... truck/
   test/
     airplane/ automobile/ bird/ ... truck/
   ```
3. Update the dataset paths in `CIFAR-10.py`, then run:
   ```bash
   python CIFAR-10.py
   ```

## API Example

`POST /predict` with an image file:

```json
{
  "class": "cat",
  "confidence": 0.4543
}
```

## Limitations

- Images are resized to 32x32, so blurry or heavily stretched photos lower confidence.
- Cat and dog are the most commonly confused classes.
- Trained for only 5 epochs with a small CNN.

## Future Improvements

- Data augmentation (flip, rotation, zoom)
- Deeper CNN with BatchNormalization
- Transfer learning (e.g. MobileNetV2, ResNet)
- Docker deployment

## Author

**Shehroz Aamir**: BSCS student, aspiring AI Engineer
GitHub: [@shehrozaamir](https://github.com/shehrozaamir)
