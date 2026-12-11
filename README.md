🏥 Disease Prediction from Medical Data

CodeAlpha Machine Learning Internship – Task 2
LIVE APP: https://breast-cancer-intelligence.streamlit.app/

📌 Project Overview

This project uses Machine Learning classification algorithms to predict whether a breast tumor is Malignant (Cancerous) or Benign (Non-Cancerous) based on medical diagnostic data.

📊 Dataset

Breast Cancer Wisconsin (Diagnostic) – UCI ML Repository (via Scikit-learn).

- Total Samples: 569
- Features: 30
- Malignant: 212
- Benign: 357
- Missing Values: 0

🛠️ Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- Matplotlib & Seaborn

🤖 Machine Learning Models

1. Logistic Regression
2. Support Vector Machine (SVM)
3. Random Forest
4. XGBoost

⚙️ Workflow

1. Data Loading and Exploration
2. Data Cleaning and Preprocessing
3. Stratified 80/20 Train-Test Split
4. Feature Scaling using StandardScaler
5. Model Training and Comparison
6. 5-Fold Cross-Validation
7. Model Evaluation and Visualization

📈 Model Performance

Model| Accuracy| ROC-AUC
Logistic Regression| 98.25%| 99.54%
SVM| 98.25%| 99.50%
Random Forest| 95.61%| 99.31%
XGBoost| 95.61%| 99.34%

Best Model: Logistic Regression

- Test Accuracy: 98.25%
- Test ROC-AUC: 0.9954
- Correct Predictions: 112/114

📉 Visualizations

- Confusion Matrix
- ROC Curve Comparison
- Random Forest Feature Importance

📁 Project Structure

Disease-Prediction/
├── main.py
├── requirements.txt
├── README.md
├── confusion_matrix.png
├── roc_curves.png
└── feature_importance.png

🚀 How to Run

git clone YOUR_GITHUB_REPOSITORY_URL
cd Disease-Prediction
pip install -r requirements.txt
streamlit run disease_dashboard.py

🎓 Key Learnings

- Medical Data Analysis
- Data Preprocessing
- Classification Algorithms
- Model Evaluation
- Cross-Validation
- Data Visualization

⚠️ Disclaimer

This project is developed for educational purposes only. It is not intended to replace professional medical diagnosis or advice.

👨‍💻 Author

Sujit Kumar
Machine Learning Intern – CodeAlpha

Task: Disease Prediction from Medical Data (Task 2)

---

⭐ If you like this project, consider giving it a star!
