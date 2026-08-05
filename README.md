# Hybrid Deep Learning Framework for Content-Based Image Retrieval (CBIR) using CLIP and CNN

## Overview

This project presents a **Hybrid Deep Learning Framework for Content-Based Image Retrieval (CBIR)** that combines the semantic understanding of **CLIP (Contrastive Language–Image Pre-training)** with the powerful visual feature extraction capabilities of **Convolutional Neural Networks (CNNs)**.

The framework retrieves visually and semantically similar images from a database based on an input query image. By leveraging both CLIP embeddings and CNN features, the system aims to improve retrieval accuracy compared to traditional CBIR approaches.

---

## Features

* Hybrid feature extraction using **CLIP** and **CNN**
* Content-Based Image Retrieval (CBIR)
* Image similarity search using deep feature embeddings
* Efficient feature indexing and retrieval
* Supports retrieval of visually similar images
* Modular and scalable architecture
* Easy to extend with additional datasets or models

---

## Technologies Used

* Python
* TensorFlow / Keras
* PyTorch
* OpenCV
* NumPy
* Scikit-learn
* Matplotlib
* PIL (Python Imaging Library)
* CLIP (OpenAI)
* CNN (Convolutional Neural Network)

---

## Project Structure

```text
Hybrid-Deep-Learning-Framework-for-CBIR-using-Clip-And-CNN/
│
├── dataset/                 # Image dataset
├── models/                  # Trained models
├── feature_vectors/         # Extracted image features
├── notebooks/              # Jupyter notebooks
├── images/                 # Sample images
├── src/                    # Source code
├── requirements.txt
├── README.md
└── main.py
```

---

## Working Principle

1. The input image is provided by the user.
2. CLIP extracts semantic image embeddings.
3. CNN extracts deep visual features.
4. The extracted features are combined to create a hybrid feature representation.
5. Similarity is computed between the query image and all database images.
6. Images with the highest similarity scores are returned as retrieval results.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/sukumar-19/Hybrid-Deep-Learning-Framework-for-CBIR-using-Clip-And-CNN.git
```

Move into the project directory:

```bash
cd Hybrid-Deep-Learning-Framework-for-CBIR-using-Clip-And-CNN
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the application:

```bash
python main.py
```

or execute the provided Jupyter Notebook:

```bash
jupyter notebook
```

Upload or specify a query image, and the system retrieves the most visually similar images from the dataset.

---

## Applications

* Reverse Image Search
* Medical Image Retrieval
* Fashion Recommendation Systems
* Digital Asset Management
* E-commerce Product Search
* Wildlife Species Identification
* Image Archive Management

---

## Results

The hybrid CLIP + CNN approach provides:

* Improved semantic understanding
* Better visual similarity matching
* Higher retrieval accuracy
* More robust performance than traditional handcrafted feature-based CBIR methods

> **Note:** Add sample retrieval screenshots or quantitative metrics (Precision@K, Recall@K, mAP, etc.) here to showcase your results.

---

## Future Enhancements

* Support larger image datasets
* Integrate Vision Transformers (ViT)
* Deploy as a web application using Flask or Streamlit
* Optimize retrieval with FAISS or Annoy
* GPU acceleration for faster inference
* Real-time image retrieval

---

## Author

**Sukumar Angalakuduru**

Bachelor of Technology (Computer Science & Engineering – Artificial Intelligence & Machine Learning)

GitHub: https://github.com/sukumar-19

---

## License

This project is intended for academic and research purposes.

Feel free to fork, improve, and contribute while giving appropriate credit.

---

## Acknowledgements

* OpenAI CLIP
* TensorFlow
* PyTorch
* OpenCV
* Scikit-learn
* Research community working on Content-Based Image Retrieval (CBIR)
