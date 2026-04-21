# Indic NLI: Multilingual Natural Language Inference

This project provides a complete solution for Natural Language Inference (NLI) across multiple Indic languages (English, Hindi, Marathi, and Gujarati). It features a fine-tuned deep learning model, a robust FastAPI backend, and a modern TypeScript-based frontend.

## 🌟 Purpose

The goal of this project is to provide a reliable tool for determining the logical relationship between two sentences (Premise and Hypothesis) in a multilingual context. Specifically, it identifies whether the hypothesis is **entailed** (logically follows) by the premise or **not**.

Supported Languages:
- 🇬🇧 English (en)
- 🇮🇳 Hindi (hi)
- 🇮🇳 Marathi (mr)
- 🇮🇳 Gujarati (gu)

---

## 🏗️ Architecture

### 1. Model Architecture
The core of this project is based on **IndicBERTv2**, a state-of-the-art multilingual model specifically designed for Indic languages.
- **Base Model**: `ai4bharat/IndicBERTv2-MLM-only`
- **Fine-tuning Task**: WNLI (Winograd Natural Language Inference) from the IndicGLUE and GLUE benchmarks.
- **Joint Training**: The model is trained on a concatenated dataset of all four languages to leverage cross-lingual transfer learning.
- **Labels**: 
    - `0`: Not Entailment
    - `1`: Entailment

### 2. Backend (API)
A **FastAPI** server wraps the trained model to provide a high-performance inference endpoint.
- **Endpoint**: `POST /predict`
- **Logic**: Tokenizes the input pair, performs a forward pass through the model, and returns the prediction with a confidence score.
- **Fallback**: Includes a fallback mechanism to the base model if the fine-tuned weights are not detected.

### 3. Frontend (UI)
A modern, responsive web interface built with **Vite**, **React**, and **TypeScript**.
- **Design**: Premium glassmorphism aesthetic with a dark theme.
- **Tech Stack**: React Hooks for state management, Axios for API communication, and CSS3 for custom animations.
- **Type Safety**: Full TypeScript implementation for robust development.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Node.js & npm

### Installation

1. **Install Python Dependencies**:
   ```bash
   pip install torch transformers datasets evaluate scikit-learn fastapi uvicorn
   ```

2. **Install Frontend Dependencies**:
   ```bash
   cd frontend
   npm install
   ```

### Running the Project

1. **Start the Backend**:
   From the root directory:
   ```bash
   python app.py
   ```
   The API will be available at `http://localhost:8000`.

2. **Start the Frontend**:
   From the `frontend` directory:
   ```bash
   npm run dev
   ```
   The UI will be available at `http://localhost:5173`.

---

## 📂 Project Structure

```text
.
├── app.py              # FastAPI Backend Server
├── model.py            # Training & Fine-tuning Script
├── README.md           # Documentation
└── frontend/           # React TS Frontend
    ├── src/
    │   ├── App.tsx     # Main UI Logic
    │   ├── App.css     # Premium Styling
    │   └── main.tsx    # Entry Point
    └── vite.config.ts  # Vite Configuration
```

## 📊 Dataset Reference
The project uses the **IndicGLUE** dataset for Indic languages and the **GLUE** benchmark for English, ensuring a high-quality ground truth for training and evaluation.
