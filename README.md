# 🎭 WayangLens AI

### Deep Learning-Based Mahabharata Wayang Character Recognition for Interactive Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://wayanglens-ai.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-D00000?style=flat&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Kaggle-Wayang%20Kulit-20BEFF?style=flat&logo=kaggle&logoColor=white)

<div align="center">

![Validation Accuracy](https://img.shields.io/badge/Validation%20Accuracy-93.46%25-brightgreen?style=flat)
![Models](https://img.shields.io/badge/Models-2-blue?style=flat)
![Classes](https://img.shields.io/badge/Classes-22-purple?style=flat)
![Dataset](https://img.shields.io/badge/Dataset-~6%2C575%20Images-blueviolet?style=flat)

<br>

### *Preserving heritage through vision and intelligence.*

**Learn · Recognize · Preserve**

</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Distribution](#-data-distribution-visualization)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview
**WayangLens AI** is an educational web application designed to support the recognition and learning of **22 Mahabharata Wayang Kulit characters** through deep learning-based image classification. It compares two pretrained convolutional neural network architectures—**MobileNetV2** and **ResNet50**—to identify Wayang characters accurately while evaluating trade-offs between accuracy, computational efficiency, and model size.

Learning traditional Wayang characters requires visual familiarity with intricate details such as crowns (*makuta*), facial features (*wanda*), and ornaments. This platform provides an interactive space to upload Wayang images, explore character profiles, practice through quizzes, and analyze model performance.

### 🎓 Academic Context
- **Developer:** Nisrina Kholilah Nazihah
- **Student ID (NIM):** 202510370110135
- **Course:** Machine Learning
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Culture / Education
- **Data Type:** Image

### 🌟 Project Highlights
- Two transfer learning models: **MobileNetV2** and **ResNet50**.
- **22 Mahabharata Wayang character classes**.
- Reproducible training, validation, and testing split.
- Best held-out testing accuracy of **`[93.46%]`** (`[ResNet50]`).
- Custom-styled **Streamlit** web application with Batik-themed UI for recognition, dataset exploration, interactive quizzes, and analytics.
- Model training and evaluation performed using Python and Jupyter notebooks.

---

## 📊 Dataset
### Dataset Information
| Attribute | Description |
| :--- | :--- |
| **Dataset** | Indonesian Wayang Kulit Mahabharata Dataset |
| **Source** | `[https://www.kaggle.com/datasets/achmatim/indonesian-wayang-traditional-puppet-show]` |
| **Total Images** | `[6,576]` |
| **Classes** | 22 Characters |
| **Model Input Dimensions** | `224 × 224 × 3` (RGB) |

### List of 22 Character Classes
`abimanyu`, `anoman`, `arjuna`, `bagong`, `baladewa`, `bima`, `buta`, `cakil`, `durna`, `dursasana`, `duryudana`, `gareng`, `gatotkaca`, `karna`, `kresna`, `nakula_sadewa`, `patih_sabrang`, `petruk`, `puntadewa`, `semar`, `sengkuni`, `togog`.

### 📈 Data Distribution Visualization
```text
Training     [XX]%  ████████████████████████████████  [Jumlah]
Validation   [XX]%  ████                              [Jumlah]
Testing      [XX]%  ████                              [Jumlah]
```

---

## ⚙️ Data Preprocessing
All models use consistent class ordering and image resizing to support fair comparison.

```text
Wayang Kulit Dataset (22 Classes)
    ↓
Exploratory Data Analysis (EDA)
    ↓
Data Splitting (Train / Val / Test)
    ↓
RGB Conversion & Resizing (224 × 224)
    ↓
Architecture-Specific Preprocessing
    ↓
Training / Validation / Testing
```

### Preprocessing Configuration
| Model | Input Preprocessing | Training Augmentation |
| :--- | :--- | :--- |
| **MobileNetV2** | `mobilenet_v2.preprocess_input` `[-1, 1]` | RandomFlip (horizontal), RandomRotation (0.1), RandomZoom (0.1) |
| **ResNet50** | `resnet50.preprocess_input` (ImageNet) | RandomFlip (horizontal), RandomRotation (0.1), RandomZoom (0.1) |

---

## 🏗️ Models Architecture

### 1️⃣ MobileNetV2 (Efficient Mobile Architecture)
MobileNetV2 uses depthwise separable convolutions and inverted residual blocks to reduce computation while preserving strong visual feature extraction.

```text
Input (224 × 224 × 3)
    ↓
MobileNetV2 Preprocessing
    ↓
MobileNetV2 (ImageNet pretrained, include_top=False)
    ↓
GlobalAveragePooling2D
    ↓
[Custom Dense / Dropout Head]
    ↓
Dense(22, Softmax)
```

### 2️⃣ ResNet50 (Residual Network)
ResNet50 utilizes residual connections (skip connections) to train deeper representations effectively and prevent vanishing gradients.

```text
Input (224 × 224 × 3)
    ↓
ResNet50 Preprocessing
    ↓
ResNet50 (ImageNet pretrained, include_top=False)
    ↓
GlobalAveragePooling2D
    ↓
[Custom Dense / Dropout Head]
    ↓
Dense(22, Softmax)
```

---

## 📊 Performance Comparison

## 📊 Performance Comparison

### 🏆 Overall Model Performance
| Model | Validation Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | `88.44%` | `0.90` | `0.88` | `0.8820` | `0.8843` |
| **ResNet50** | `93.46%` | `0.94` | `0.94` | `0.9360` | `0.9347` |

### ⚡ Model Comparison Notes
- **MobileNetV2:** Lightweight architecture with faster inference and smaller memory footprint, achieving **88.44%** validation accuracy.
- **ResNet50:** Deeper residual architecture with higher feature extraction capacity, achieving **93.46%** validation accuracy (best overall model).

---

## 🎨 Key Features
The Streamlit application is organized into five main pages:
- **🏠 Home:** Overview of WayangLens AI, project highlights, and quick navigation.
- **🧪 Testing / Dataset:** Upload a Wayang image for real-time classification and explore the 22 character classes.
- **🎯 Quiz:** Interactive multiple-choice quiz to test knowledge of Mahabharata Wayang characters.
- **📈 Analytics:** Model performance comparison, evaluation metrics, and visualization charts.
- **ℹ️ About:** Academic project details, developer profile, and dataset information.

---

## 🚀 Installation

### Prerequisites
- Python **3.11** (recommended for TensorFlow & Streamlit Cloud compatibility)
- Git and pip
- Visual Studio Code (optional, for editing and notebook reproduction)

### Step 1: Clone Repository
```bash
git clone https://github.com/nisrinakholilah/wayanglens-ai.git
cd wayanglens-ai
```

### Step 2: Create a Virtual Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application
```bash
streamlit run src/app.py
```
Open the local URL displayed in the terminal (normally `http://localhost:8501`).

---

## 💻 Usage
1. Open the web app and navigate to the **Testing** page.
2. Upload a clear image (`.jpg`, `.jpeg`, or `.png`) of a Mahabharata Wayang character.
3. Choose the model (**MobileNetV2** or **ResNet50**).
4. View the predicted character name, confidence score, and class probabilities.
5. Explore the **Quiz** and **Analytics** pages for interactive learning and evaluation insights.

---

## 🌐 Live Demo
🚀 **Try WayangLens AI Online**

- **Public Demo:** [wayanglens-ai.streamlit.app](https://wayanglens-ai.streamlit.app/)
- **Local Demo:** `http://localhost:8501`

---

## 📁 Project Structure
```text
wayanglens-ai/
│
├── .devcontainer/
├── assets/                   # Background Batik & UI images
├── data/                     # Dataset folders (22 Wayang character classes)
├── models/                   # Trained MobileNetV2 & ResNet50 model files
├── notebooks/                # Training & evaluation Jupyter notebooks
├── src/
│   └── app.py                # Main Streamlit web application
│
├── .gitignore                # Excludes cache & environment files
├── README.md                 # Project documentation
└── requirements.txt          # Python dependencies
```

---

## 🛠️ Technologies Used
- **Deep Learning:** TensorFlow, Keras (MobileNetV2, ResNet50)
- **Web Framework:** Streamlit
- **Data Processing:** NumPy, Pandas, Pillow
- **Visualization:** Matplotlib
- **Development Environment:** Visual Studio Code, Jupyter Notebook, Git & GitHub

---

## 📈 Future Improvements
1. Expand dataset coverage to include more Wayang characters (e.g., Ramayana epic).
2. Add real-time webcam detection with bounding boxes.
3. Integrate Grad-CAM visualizations to highlight key character features used by the model.
4. Deploy lightweight TFLite model for mobile devices.

---

## 📚 References
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👩‍💻 Contributors
- **Nisrina Kholilah Nazihah** - Machine Learning & Web Application Developer
  - NIM: 202510370110135
  - Institution: Universitas Muhammadiyah Malang
  - Course: Machine Learning (UAP)
  - GitHub: [@nisrinakholilah](https://github.com/nisrinakholilah)

---

## 📝 License
This project is created for academic purposes (Machine Learning Final Practical Examination - UAP).

---

## 🙏 Acknowledgments
- The Machine Learning course and Informatics Laboratory at Universitas Muhammadiyah Malang.
- TensorFlow, Keras, and Streamlit open-source communities.
- Indonesian Wayang Kulit dataset contributors.

---

## 📞 Contact
- **Repository:** [WayangLens AI on GitHub](https://github.com/nisrinakholilah/wayanglens-ai)
- **Live Demo:** [WayangLens AI on Streamlit Cloud](https://wayanglens-ai.streamlit.app/)
- **Developer:** [@nisrinakholilah](https://github.com/nisrinakholilah)

---

## 📊 Quick Stats
| Metric | Value |
| :--- | :--- |
| **Best Validation Accuracy** | `93.46%` (`ResNet50`) |
| **Models Trained** | 2 (MobileNetV2 & ResNet50) |
| **Character Classes** | 22 |
| **Validation Images** | `1,315` (20% split) |
| **Total Images** | `~6,575` |