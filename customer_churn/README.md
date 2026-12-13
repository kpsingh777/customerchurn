# Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to churn using the Telco Customer Churn dataset.

## Project workflow

1. Explore the customer dataset and perform exploratory data analysis (EDA).
2. Clean and preprocess the data.
3. Create tenure groups and apply one-hot encoding to categorical features.
4. Train and evaluate Decision Tree and Random Forest classifiers.
5. Use SMOTEENN to address class imbalance.
6. Save the trained Random Forest model and use it to predict churn for a new customer.

## Files

- `Churn Analysis - EDA.ipynb` — exploratory data analysis.
- `Churn Analysis - Model Building.ipynb` — preprocessing, model training, and evaluation.
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — original dataset.
- `tel_churn.csv` — processed, encoded dataset used for model training and feature alignment.
- `model.sav` — saved Random Forest model.
- `predict.py` — command-line script to enter one customer's details and get a churn prediction.

## Run the prediction script

Install the required packages:

```bash
pip install pandas scikit-learn imbalanced-learn
```

From this directory, run:

```bash
python predict.py
```

Enter the customer's details when prompted. The script prints the predicted churn outcome and estimated churn probability.

## Notes

- The model expects the same input categories and feature preprocessing used during training.
- The notebook's current SMOTEENN workflow resamples the data before the train-test split. For a rigorous evaluation, split the original data first and apply resampling only to the training data (ideally within an imbalanced-learn pipeline). Reported evaluation scores may otherwise be optimistic.
- This repository is presented as a Python machine learning project with command-line prediction; it does not require a Flask web application or frontend.
