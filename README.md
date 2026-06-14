# 🌳 Decision Tree Classification

A beginner-friendly data science project that demonstrates how **Decision Tree Classification** works — from raw data to a trained and evaluated model.

> **Created by:** Yasin Dehghani  
> **Dataset:** `parental_genetics_child_traits.csv`

---

## 📌 Project Overview

This project walks through the complete pipeline of a classification task using a Decision Tree model. It covers data loading, exploration, preprocessing, model training, and evaluation — making it ideal for those new to machine learning and scikit-learn.

---

## 🔧 Libraries Used

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
```

---

## 📂 Project Steps

### 1. 📥 Import Libraries & Load Data

First, we import the necessary libraries and load the dataset into a Pandas DataFrame.

```python
import pandas as pd
import numpy as np

df = pd.read_csv("parental_genetics_child_traits.csv")
```

### 2. 🔍 Exploratory Data Analysis (EDA)

Before training any model, we inspect the data to understand its structure and check for missing values or anomalies.

```python
df.info()       # Check data types and null values
df.describe()   # Summary statistics for numerical columns
df.head()       # Preview the first few rows
```

### 3. 🧹 Data Preprocessing

We select the **features** (input variables) and the **target** (output variable), then split the data into training and test sets.

```python
X = df.drop("target_column", axis=1)   # Features
y = df["target_column"]                 # Target label

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 4. 🌲 Training the Decision Tree Model

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
```

### 5. 📊 Model Evaluation

We evaluate the model using several metrics to check for **overfitting** or **underfitting** and ensure it generalizes well to unseen data.

```python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Percentage of correctly classified samples |
| **Precision** | How many predicted positives are actually positive |
| **Recall** | How many actual positives were correctly identified |
| **F1 Score** | Harmonic mean of Precision and Recall |
| **Confusion Matrix** | Table showing TP, TN, FP, FN counts |

---

## ⚠️ Avoiding Overfitting & Underfitting

- **Overfitting**: The model memorizes training data but fails on test data → high train accuracy, low test accuracy.
- **Underfitting**: The model is too simple to capture patterns → low accuracy on both sets.

To address this, we can tune hyperparameters like `max_depth`, `min_samples_split`, and use cross-validation.

---

## 📁 Repository Structure

```
📦 Decision-Tree-Classification
 ┣ 📄 parental_genetics_child_traits.csv
 ┣ 📓 decision_tree_classification.ipynb
 ┗ 📄 README.md
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Decision-Tree-Classification.git
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn
   ```
3. Open the notebook:
   ```bash
   jupyter notebook decision_tree_classification.ipynb
   ```

---

## 📬 Contact

Feel free to open an issue or reach out if you have any questions or suggestions!
