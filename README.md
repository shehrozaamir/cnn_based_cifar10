# 🧠 CIFAR-10 Vision AI - CNN Image Classification System

A production-ready Deep Learning Computer Vision web application powered by **TensorFlow / Keras Convolutional Neural Network (CNN)** and **FastAPI**, with a responsive Cyberpunk & Glassmorphism UI.

---

## 🚀 Key Features

- **Convolutional Neural Network (CNN)**:
  - Input: `32x32x3` RGB image
  - Convolution + ReLU + MaxPooling2D layers for hierarchical feature extraction
  - Fully Connected Dense layer with Dropout (0.5) for regularization
  - Softmax classification across **10 CIFAR-10 categories**:
    - ✈️ Airplane, 🚗 Automobile, 🐦 Bird, 🐱 Cat, 🦌 Deer, 🐶 Dog, 🐸 Frog, 🐴 Horse, 🚢 Ship, 🚚 Truck
- **FastAPI Asynchronous Backend**:
  - High-performance image ingestion via `/predict` endpoint
  - Real-time tensor downscaling (32×32) and normalization
  - Ranked probability distributions and inference latency tracking
- **Modern Glassmorphic UI**:
  - Interactive Drag & Drop image upload zone
  - **Clipboard image paste support (Ctrl+V)**
  - Dual Preview: Original High-Res vs. 32×32 Pixelated CNN Input Tensor
  - One-click Preset Samples for immediate testing without local files
  - Live animated softmax probability bars with glowing hero cards

---

## 🛠️ Local Development & Testing

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Application
```bash
uvicorn app:app --reload --port 8000
```

### 3. Open in Browser
- **Web UI**: [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

---

## 🌐 Deploying to Render.com

1. Initialize git and commit:
   ```bash
   git init
   git add .
   git commit -m "Deploy CIFAR-10 CNN FastAPI application"
   ```
2. Push your repository to **GitHub**.
3. Go to [Render Dashboard](https://dashboard.render.com).
4. Click **New +** -> **Web Service**.
5. Connect your GitHub repository.
6. Render will automatically detect `render.yaml` or you can configure:
   - **Runtime**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Environment Variable**: `PYTHON_VERSION = 3.11.9`
7. Click **Create Web Service**!
