# 🧠 Distress Prediction in Cancer Patients and Their Caregivers

## 📌 Overview

**Distress Prediction in Cancer Patients and Their Caregivers** is a Machine Learning project designed to analyze and predict emotional distress among cancer patients and their caregivers using survey-based psychosocial and care-related data.

Cancer affects not only patients but also caregivers, who may experience anxiety, financial stress, social difficulties, sleep problems, and challenges associated with managing patient care. Early identification of distress can help healthcare professionals identify individuals who may require additional psychological or social support.

This project applies a complete machine learning pipeline covering:

* Data preprocessing and cleaning
* Missing-value handling
* Categorical feature encoding
* Feature standardization
* Class balancing
* Principal Component Analysis (PCA)
* Multiple classification algorithms
* Regression-based distress prediction
* Model comparison
* Overfitting detection
* Data leakage prevention
* Evaluation on unseen/actual data
* Confusion matrices and learning curves
* Feature-importance analysis

---

## 🎯 Objectives

The primary objectives of this project are:

1. Identify factors associated with emotional distress among cancer patients and caregivers.
2. Develop machine learning models capable of predicting distress levels.
3. Compare multiple machine learning algorithms.
4. Reduce dimensionality using PCA where appropriate.
5. Prevent data leakage during preprocessing and model training.
6. Detect and analyze model overfitting.
7. Evaluate model performance on actual/unseen data rather than relying only on training performance.
8. Determine which psychosocial and care-related factors contribute most strongly to distress.

---

## 🏥 Problem Statement

Cancer-related distress can result from several interacting factors, including:

* Anxiety
* Financial difficulties
* Social problems
* Sleep disturbances
* Care-management burden
* Demographic characteristics
* Overall caregiving responsibilities

Traditional assessment methods rely heavily on questionnaires and clinical evaluation.

The objective of this project is to investigate whether machine learning can use these collected responses to:

> **Identify and predict emotional distress in cancer patients and their caregivers.**

The system is intended as a **decision-support/research tool**, not as a replacement for professional psychological or medical diagnosis.

---

# 📊 Dataset

The project uses survey-based datasets containing patient and caregiver responses.

The datasets used during development include:

```text
patient_balanced1.csv
patient_1000.csv
caregivers_balanced1.csv
caregivers_actual.xlsx
```

The project works with both:

### Balanced datasets

Balanced datasets are used during model development/training to reduce the effect of class imbalance and provide models with a more representative distribution of target classes.

### Actual datasets

Actual/unseen data is used to evaluate how well the trained models generalize beyond the balanced training dataset.

This distinction is particularly important because a model can achieve very high performance on training/balanced data while performing considerably worse on real-world data.

---

# 🧾 Important Features

The caregiver dataset contains variables associated with different dimensions of caregiver well-being.

Important features used in the modeling process include:

| Feature                 | Description                              |
| ----------------------- | ---------------------------------------- |
| `sleep_score`           | Sleep-related assessment                 |
| `Financial_Score`       | Financial stress/burden                  |
| `Social_Score`          | Social-related difficulties              |
| `Anxiety_Score`         | Anxiety-related assessment               |
| `Care_Management_Score` | Difficulty associated with managing care |
| `Gender`                | Demographic feature                      |

The project also works with distress-related target variables.

### Classification Target

```text
Rating
```

The classification task predicts the relevant distress/rating category.

### Regression Target

```text
Caregiver_distress_index
```

The regression task attempts to estimate the caregiver distress index as a continuous value.

---

# 🔬 Machine Learning Pipeline

The overall pipeline can be represented as:

```text
Cancer Patient / Caregiver Survey Data
                │
                ▼
        Data Collection
                │
                ▼
        Data Cleaning
                │
                ▼
     Missing Value Handling
                │
                ▼
     Categorical Encoding
                │
                ▼
       Feature Selection
                │
                ▼
       Feature Scaling
                │
                ▼
      ┌─────────┴─────────┐
      │                   │
      ▼                   ▼
 Classification        Regression
      │                   │
      ▼                   ▼
 Multiple ML Models   Regression Models
      │                   │
      └─────────┬─────────┘
                ▼
       Model Evaluation
                │
                ▼
       Overfitting Analysis
                │
                ▼
       Actual Data Testing
                │
                ▼
       Best Model Analysis
```

---

# 🧹 Data Preprocessing

The preprocessing stage includes several important steps.

## 1. Data Cleaning

The raw survey data is inspected for:

* Missing values
* Invalid values
* Duplicate records
* Incorrect data types
* Inconsistent categorical values

---

## 2. Missing Value Handling

Missing observations are handled before model training to ensure that machine learning algorithms receive valid numerical/categorical inputs.

---

## 3. Categorical Encoding

Categorical variables such as gender are transformed into numerical representations suitable for machine learning algorithms.

---

## 4. Feature Standardization

Numerical features are standardized where required.

The project uses:

```python
StandardScaler
```

Standardization is particularly important for algorithms such as:

* KNN
* SVM
* Logistic Regression
* PCA

---

# ⚖️ Class Balancing

One of the important challenges in healthcare datasets is **class imbalance**.

If one distress category contains significantly more observations than another, a model may become biased toward the majority class.

Balanced datasets were therefore used during model development.

However, model performance was also examined against actual/unseen data to avoid reporting misleadingly high performance.

---

# 📉 Principal Component Analysis (PCA)

**Principal Component Analysis (PCA)** was investigated as a dimensionality-reduction technique.

PCA transforms the original feature space into a smaller number of principal components while retaining as much variance as possible.

Conceptually:

```text
Original Features
      │
      ▼
Standardization
      │
      ▼
      PCA
      │
      ▼
Principal Components
      │
      ▼
Machine Learning Model
```

PCA can help:

* Reduce dimensionality
* Remove redundant information
* Improve computational efficiency
* Visualize high-dimensional data
* Investigate the underlying structure of the dataset

Cumulative explained variance and PCA components were analyzed to determine the amount of information retained.

---

# 🤖 Classification Models

Several classification algorithms were compared.

### Models investigated

* Logistic Regression
* Gaussian Naive Bayes
* K-Nearest Neighbors
* Support Vector Machine (RBF)
* Perceptron
* Decision Tree
* Random Forest
* Extra Trees
* Gradient Boosting

This comparison helps determine whether the distress classification problem is better handled by:

* Linear models
* Distance-based models
* Kernel-based models
* Tree-based models
* Ensemble methods

---

# 📈 Regression Models

Regression models were also investigated for predicting the continuous:

```text
Caregiver_distress_index
```

Models included:

* Linear Regression
* Ridge Regression
* Lasso Regression
* Support Vector Regression
* Random Forest Regression
* Gradient Boosting Regression

Regression performance was evaluated using metrics such as:

* RMSE
* R² Score

---

# 📏 Evaluation Metrics

## Classification

The classification models were evaluated using:

### Accuracy

Measures the proportion of correctly classified observations.

```text
Accuracy =
Correct Predictions / Total Predictions
```

### F1 Score

The F1 score combines precision and recall:

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 is particularly useful when class distributions are not perfectly balanced.

### Confusion Matrix

A confusion matrix was used to inspect:

* True Positives
* True Negatives
* False Positives
* False Negatives

---

## Regression

Regression models were evaluated using:

### RMSE

Root Mean Squared Error measures the average magnitude of prediction errors.

### R² Score

R² measures how much of the variation in the target variable is explained by the model.

---

# 🔍 Overfitting Analysis

A major focus of the project was identifying **overfitting**.

Tree-based ensemble algorithms such as:

* Random Forest
* Gradient Boosting

can achieve very high training performance while failing to generalize to unseen data.

Therefore, the project does not rely solely on training accuracy.

Instead, performance is compared across:

```text
Training Data
       │
       ▼
Validation / Test Data
       │
       ▼
Actual / Unseen Data
```

This allows the difference between memorization and genuine generalization to be investigated.

---

# 🛡️ Data Leakage Prevention

Data leakage is especially important in this project because preprocessing the entire dataset before splitting can allow information from the test set to influence the training process.

The intended pipeline is:

```text
Raw Data
   │
   ▼
Train / Test Split
   │
   ├───────────────┐
   ▼               ▼
Training Data    Test Data
   │
   ▼
Fit Scaler/PCA
   │
   ▼
Transform Training Data
   │
   └──────────────┐
                  ▼
            Transform Test Data
```

Transformers such as `StandardScaler` and PCA should be fitted using training data only.

This prevents information from the test dataset from leaking into the model during training.

---

# 📊 Experimental Results

One of the reported evaluation experiments used:

```text
Training samples: 142
Actual/unseen test samples: 103
```

The reported classification performance was approximately:

| Metric   |      Score |
| -------- | ---------: |
| Accuracy | **94.17%** |
| F1 Score | **94.26%** |

These results demonstrate strong predictive performance in the evaluated experiment.

However, performance metrics should be interpreted together with the dataset construction, class balancing, preprocessing procedure, and sample size rather than treating accuracy alone as proof of clinical validity.

---

# 📈 Visualizations

The project includes/was designed to analyze several visualizations:

### Dataset Analysis

* Class distribution
* Age distribution
* Feature distributions
* Correlation heatmaps

### PCA Analysis

* Explained variance
* Cumulative explained variance
* PCA component analysis

### Model Evaluation

* Accuracy comparison
* F1-score comparison
* Confusion matrices
* Learning curves
* ROC/PR analysis where applicable

### Regression Analysis

* Actual vs predicted values
* Residual plots

### Interpretability

* Random Forest feature importance
* Feature contribution analysis

These visualizations help understand not only **how accurate the model is**, but also **why the model behaves the way it does**.

---

# 🧠 Key Insights

The project highlights several important machine learning considerations in healthcare datasets:

### 1. High training accuracy does not guarantee generalization

Complex models can memorize patterns in relatively small datasets.

### 2. Balanced data can improve model training

Class balancing can prevent the model from simply predicting the majority class.

### 3. Actual data provides a more meaningful test

Testing on actual/unseen observations helps determine whether the model generalizes beyond the artificially balanced training distribution.

### 4. Preprocessing must be leakage-safe

Scaling, PCA, and other transformations must be learned from training data rather than the entire dataset.

### 5. Model comparison is important

There is no universal best algorithm. Linear, kernel-based, distance-based, and ensemble algorithms should be evaluated against the same experimental setup.

---

# 🛠️ Technologies Used

## Programming Language

```text
Python
```

## Machine Learning

```text
Scikit-learn
```

## Data Processing

```text
Pandas
NumPy
```

## Visualization

```text
Matplotlib
```

## Machine Learning Techniques

```text
Classification
Regression
PCA
Feature Scaling
Class Balancing
Model Evaluation
Feature Importance
```

---

# 📁 Suggested Project Structure

```text
Distress-Prediction/
│
├── datasets/
│   ├── patient_balanced1.csv
│   ├── patient_1000.csv
│   ├── caregivers_balanced1.csv
│   └── caregivers_actual.xlsx
│
├── notebooks/
│   ├── data_analysis.ipynb
│   ├── preprocessing.ipynb
│   ├── classification.ipynb
│   ├── regression.ipynb
│   └── model_comparison.ipynb
│
├── models/
│   └── trained_models/
│
├── results/
│   ├── confusion_matrix/
│   ├── learning_curves/
│   ├── pca/
│   └── model_comparison/
│
├── src/
│   ├── preprocessing.py
│   ├── classification.py
│   ├── regression.py
│   └── evaluation.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone <repository-url>
cd Distress-Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 📦 Main Dependencies

Example dependencies include:

```text
numpy
pandas
scikit-learn
matplotlib
openpyxl
```

Install them using:

```bash
pip install numpy pandas scikit-learn matplotlib openpyxl
```

---

# ▶️ Running the Project

After installing the dependencies, run the appropriate notebook or Python script.

For example:

```bash
jupyter notebook
```

Then execute the pipeline in the following order:

```text
1. Data Loading
2. Exploratory Data Analysis
3. Data Cleaning
4. Preprocessing
5. Train/Test Split
6. Scaling
7. PCA
8. Model Training
9. Model Comparison
10. Evaluation
11. Overfitting Analysis
12. Actual Data Evaluation
```

---

# 🔬 Research Significance

The project demonstrates how machine learning can be applied to a healthcare-related psychological assessment problem.

Instead of treating machine learning as simply a classification task, the project investigates the complete modeling process:

```text
Data Quality
     ↓
Feature Engineering
     ↓
Data Distribution
     ↓
Dimensionality Reduction
     ↓
Model Selection
     ↓
Generalization
     ↓
Interpretability
```

This makes the project relevant not only as an ML implementation but also as an investigation into the reliability of predictive models on healthcare survey data.

---

# ⚠️ Limitations

The project has several limitations:

* The available dataset is relatively small.
* Survey responses may contain subjective bias.
* Balanced datasets may not perfectly represent real-world distributions.
* Model performance can vary depending on preprocessing and dataset splits.
* High predictive performance does not establish clinical validity.
* The model should not be used as a standalone medical or psychological diagnostic system.
* Further validation on larger, diverse, and independently collected datasets would be required before clinical deployment.

---

# 🔮 Future Improvements

Potential future improvements include:

* Collecting a larger real-world dataset.
* Performing external validation on an independent cohort.
* Hyperparameter optimization using cross-validation.
* More rigorous nested cross-validation.
* SHAP-based model explainability.
* Calibration analysis.
* ROC-AUC and Precision-Recall analysis.
* Developing an interactive prediction interface.
* Deploying the trained model as a REST API.
* Building a healthcare dashboard for researchers or clinicians.
* Investigating explainable AI techniques for distress prediction.
* Comparing additional ensemble and deep-learning approaches where justified by dataset size.

---

# 👨‍💻 Project Team

**Project:** Distress Prediction in Cancer Patients and Their Caregivers

**Domain:** Machine Learning / Healthcare Analytics / Predictive Modeling

**Primary Technologies:**

```text
Python
Pandas
NumPy
Scikit-learn
Matplotlib
PCA
Machine Learning
```

---

# 📜 Disclaimer

This project is intended for **academic and research purposes**.

The predictions generated by the models should not be interpreted as medical, psychological, or clinical diagnoses.

Any real-world healthcare deployment would require extensive clinical validation, appropriate privacy protections, ethical review, and validation by qualified healthcare professionals.

---

# ⭐ Conclusion

The **Distress Prediction in Cancer Patients and Their Caregivers** project demonstrates an end-to-end machine learning workflow for analyzing and predicting emotional distress using survey-based healthcare data.

The project emphasizes not only predictive performance but also:

* Robust preprocessing
* PCA and dimensionality reduction
* Class imbalance
* Data leakage prevention
* Overfitting detection
* Model comparison
* Generalization to actual data
* Model evaluation
* Interpretability

The reported experiment achieved approximately **94.17% accuracy and 94.26% F1 score** on the evaluated unseen dataset, while the broader analysis highlights the importance of validating such results carefully before considering real-world healthcare applications.
