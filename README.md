# Handwritten Digit Classification using Ensemble Learning

This project demonstrates the use of **ensemble machine learning techniques** for handwritten digit classification using the **Scikit-Learn Digits Dataset**.  
The notebook explores multiple models, compares their performance, and improves accuracy using **hyperparameter tuning and stacking methods**.

---

## Project Overview

The goal of this project is to classify handwritten digits (0–9) using various machine learning models and compare their performance.

The workflow includes:

- Data loading and preprocessing
- Train / validation / test split
- Training multiple models
- Model comparison
- Hyperparameter tuning using GridSearchCV
- Feature importance visualization
- Stacking ensemble method

---

## Dataset

The project uses the **Scikit-learn Digits Dataset**.

- **1797 samples**
- **64 features per sample**
- Each sample represents an **8×8 grayscale image of a handwritten digit**

Each pixel intensity is represented as a feature:

```
pixel_0_0 ... pixel_7_7
```

Target labels:

```
0,1,2,3,4,5,6,7,8,9
```

---

## Tech Stack

- Python
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Models Implemented

### 1. Decision Tree
A basic tree-based model used as the baseline.

Accuracy (Validation Set):

```
0.825
```

---

### 2. Bagging + Decision Trees

Bagging reduces variance by training multiple trees on bootstrapped datasets.

Configuration:

- 50 estimators
- Bootstrap sampling

Accuracy:

```
0.927
```

---

### 3. Random Forest

Random Forest improves bagging by introducing **feature randomness**.

Configuration:

- 100 trees
- max_features = sqrt
- bootstrap enabled

Accuracy:

```
0.983
```

---

## Hyperparameter Tuning

GridSearchCV was used to optimize the Random Forest model.

Parameters explored:

```
n_estimators: [50, 100, 150]
max_features: ['sqrt', 'log2', None]
max_depth: [None, 10, 20, 30]
```

Best Parameters:

```
max_depth = None
max_features = sqrt
n_estimators = 100
```

Best Cross-Validation Score:

```
0.9656
```

---

## Feature Importance

Random Forest provides feature importance scores to identify which pixels contribute most to classification.

The notebook visualizes the **top 20 most important features**.

---

## Stacking Ensemble

A stacking classifier was implemented to further improve performance.

Base Models:

- Decision Tree
- Support Vector Machine
- K-Nearest Neighbors

Meta Model:

- Logistic Regression

Final Accuracy:

```
0.9861
```

---

## Model Comparison

| Model | Accuracy |
|------|------|
| Decision Tree | 0.82 |
| Bagging | 0.92 |
| Random Forest | 0.98 |
| Stacking | **0.986** |

Stacking provided the best performance.

---

## Project Structure

```
digit-classification-ensemble/
│
├── digit_ensemble.ipynb
├── README.md
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/digit-classification-ensemble.git
cd digit-classification-ensemble
```

Install dependencies:

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

---

## Running the Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```
digit_ensemble.ipynb
```

Run all cells to reproduce the results.

---

## Key Learning Outcomes

- Understanding ensemble learning methods
- Comparing bagging vs random forest
- Hyperparameter tuning using GridSearchCV
- Using stacking for model improvement
- Feature importance analysis

---

## Future Improvements

Possible extensions:

- Use **Gradient Boosting / XGBoost**
- Implement **Deep Learning (CNN) for digit recognition**
- Apply **cross-validation visualization**
- Deploy the model using **FastAPI or Flask**
