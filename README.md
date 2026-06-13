# Credit Card Default Prediction

## Author(s)

Vishal Tyagi, Om Baval, and Vishakha Sharma

## Abstract

This project investigates the task of predicting credit card defaults using supervised machine learning. The analysis uses the UCI Default of Credit Card Clients dataset and compares four candidate models: Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Model performance is evaluated using accuracy, precision, recall, F1 score, and ROC-AUC. The workflow includes data preparation, exploratory data analysis, model training, hyperparameter tuning, and interpretability analysis using SHAP values.

## Introduction

Credit default prediction is a critical component of consumer credit risk management. Accurate models help financial institutions identify customers who are likely to default, reduce losses, and allocate credit limits responsibly. This project applies classical machine learning techniques to the UCI Default of Credit Card Clients dataset, with the goal of developing a reproducible and interpretable prediction pipeline.

## Dataset

The dataset is sourced from the UCI Machine Learning Repository and is stored in the file `default of credit card clients.xls`. The dataset includes approximately 30,000 records and 24 predictive features, such as credit limit, payment history, bill statements, and demographic characteristics. The target variable is whether a client defaults on their credit card payment in the following month.

## Methodology

### Data Preparation

The dataset is cleaned and preprocessed to support model training. This process includes:

- renaming the target column to `default`;
- grouping rare category values in education and marriage features;
- encoding categorical variables with one-hot encoding;
- scaling numerical features using standardization.

### Exploratory Data Analysis

Exploratory analysis examines the distribution of credit limit, demographic characteristics, and relationships between features and the target label. Correlation analysis is used to identify strong predictors and assess multicollinearity.

### Model Training

Four baseline models are trained and evaluated on a held-out test set:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Performance is measured using accuracy, precision, recall, F1 score, and ROC-AUC. ROC curves are generated to compare the classification trade-offs of each model.

### Hyperparameter Tuning

The best-performing tree-based models are tuned via grid search. The tuning process optimizes parameters such as tree depth, number of estimators, learning rate, and minimum samples split. The tuned models are compared using cross-validation performance and test set metrics.

### Explainability

Model explainability is addressed using feature importance rankings and SHAP (SHapley Additive exPlanations) analysis. SHAP provides insight into the most influential features and how they contribute to the probability of default.

## Results

The repository contains saved model artifacts for both baseline and tuned models. The best performing model is selected based on balanced ROC-AUC and F1 performance. Detailed results are available in the notebook `notebooks/credit_card_default_prediction_clean.ipynb`.

## Discussion

Preliminary analysis indicates that payment history and recent bill statement values are among the strongest predictors of default. The tuned Gradient Boosting model achieves the best trade-off between recall and precision, making it a strong candidate for production scoring.

## Conclusion

This project demonstrates a complete predictive modeling pipeline for credit card default using established machine learning methods and interpretability tools. The resulting analysis is suitable for report generation, decision support, and deployment preparation.

## Repository Contents

- `src/train_models.py` — baseline model training script
- `src/tune_models.py` — hyperparameter tuning script
- `notebooks/credit_card_default_prediction_clean.ipynb` — complete notebook with analysis, visualizations, and explanations
- `models/` — saved baseline models and artifacts
- `models/tuned/` — tuned model artifacts and results
- `requirements.txt` — project dependencies

## Usage Instructions

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install required packages:

```bash
pip install -r requirements.txt
```

3. Execute baseline training:

```bash
python src/train_models.py --data "default of credit card clients.xls" --out models
```

4. Execute hyperparameter tuning:

```bash
python src/tune_models.py --data "default of credit card clients.xls" --out models/tuned
```

5. Review the notebook for detailed analysis and visualizations:

```bash
jupyter notebook notebooks/credit_card_default_prediction_clean.ipynb
```

## References

American Psychological Association. (2020). *Publication manual of the American Psychological Association* (7th ed.).

UCI Machine Learning Repository. Default of Credit Card Clients Dataset.
