# 📊 Logistic Regression Classification Project

This project implements a machine learning classification pipeline using Logistic Regression.

The dataset is loaded from a CSV file, preprocessed with feature scaling, and evaluated using accuracy score and a confusion matrix visualization.

---

## 📌 Project Overview

The workflow includes:

- Loading dataset with Pandas
- Splitting data into training and test sets
- Feature scaling using StandardScaler
- Training a Logistic Regression model
- Making predictions
- Evaluating model performance
- Visualizing results using a Confusion Matrix

---

## 🛠️ Technologies & Libraries Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## ⚙️ Machine Learning Pipeline

1. Data Loading  
   The dataset is loaded using `pd.read_csv()`.

2. Feature & Label Separation  
   - X → All columns except the last  
   - y → Last column (target)

3. Train-Test Split  
   80% training / 20% testing  
   `random_state=19` for reproducibility.

4. Feature Scaling  
   StandardScaler is applied to normalize features.

5. Model Training  
   Logistic Regression (`max_iter=2000`)

6. Evaluation  
   - Accuracy Score  
   - Confusion Matrix Visualization

---

## 📈 Evaluation Metrics

- Accuracy Score
- Confusion Matrix

The confusion matrix visualization helps analyze:
- True Positives
- True Negatives
- False Positives
- False Negatives

Darker diagonal values indicate better classification performance.

## 💡 Author

Built as part of my Machine Learning learning journey.
