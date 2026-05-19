# SMOTE From Scratch for Handling Imbalanced Datasets

This is a beginner-friendly Machine Learning project that demonstrates how to implement the **SMOTE** (Synthetic Minority Oversampling Technique) algorithm completely from scratch without using advanced libraries like `imbalanced-learn`.

## 📌 Project Overview
In real-world datasets, we often face **Class Imbalance**, where one category has significantly more examples than another (e.g., normal vs. fraudulent transactions, benign vs. malignant tumors). 
If we train a model on imbalanced data, it often becomes biased toward the majority class. 

**SMOTE** solves this by generating synthetic (fake but realistic) data points for the minority class to balance the dataset.

In this project, we:
1. Load a dataset with class imbalance.
2. Implement the SMOTE algorithm mathematically from scratch.
3. Compare the dataset's distribution before and after SMOTE.
4. Train a simple Logistic Regression model to see how accuracy and predictions improve.

## 🧠 What is SMOTE?
SMOTE stands for **Synthetic Minority Oversampling Technique**. Instead of simply duplicating existing minority samples (which can lead to overfitting), SMOTE creates new, synthetic samples by interpolating between existing ones.

## ❓ Why is SMOTE Needed?
If a dataset has 99% "Normal" samples and 1% "Fraud" samples, a model could just predict "Normal" every time and still achieve 99% accuracy. However, it would completely fail to catch the frauds! SMOTE helps the model learn the patterns of the minority class by giving it more examples.

## 🛠️ Technologies Used
- **Python**: Core programming language
- **Streamlit**: For the interactive Web UI
- **Pandas & NumPy**: For data manipulation and mathematical operations
- **Scikit-Learn**: For the Logistic Regression model and evaluation metrics
- **Matplotlib & Seaborn**: For plotting simple and clean graphs

## 🚀 How to Run the Project

1. **Clone or Download the Repository**
   Make sure you have all the files (`app.py`, `requirements.txt`, `dataset.csv`).

2. **Install Dependencies**
   Open your terminal and run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit App**
   Start the application by running:
   ```bash
   streamlit run app.py
   ```

4. **View the App**
   Open your browser and go to `http://localhost:8501`.

## 📸 Screenshots

*(Add screenshots of your working Streamlit application here)*
- Imbalanced Dataset Graph
- Balanced Dataset Graph
- Model Accuracy Comparison

## 🌟 Future Improvements
- Allow users to upload their own custom CSV datasets.
- Add more classification models to compare (e.g., Random Forest, Decision Trees).
- Implement different variations of SMOTE (like Borderline-SMOTE).
- Add support for datasets with more than 2 classes (multiclass SMOTE).
