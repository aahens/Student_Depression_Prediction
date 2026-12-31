# Student Depression Screening Dashboard

A classification project on the **Student Depression Dataset** (27,901 students in India).
The model predicts whether a student is likely to be depressed (1 = yes, 0 = no) from their
academic pressure, financial stress, sleep, diet and other survey answers.

> This is a learning project and a screening aid only. It is not a diagnosis.
> In India, Tele-MANAS offers free mental health support on **14416**.

## What is in this repository

| File | What it is |
|---|---|
| `Depression_classification.ipynb` | Load, explore, clean, visualise, split, train and evaluate the models |
| `app.py` | Streamlit dashboard: Predict, Model performance, Data insights |
| `depression_model.pkl` | The saved best model (Logistic Regression pipeline) |
| `depression_schema.json` | Input ranges, options and test results used by the app |
| `Student Depression Dataset.csv` | The dataset |
| `requirements.txt` | Python packages |

## Models compared

Logistic Regression, Decision Tree, KNN, Naive Bayes, SVM and Random Forest, against a
majority-class baseline. Logistic Regression was best: about 84 % accuracy, 88 % recall
and ROC-AUC 0.92 on the test set.

## Run it on your own computer

```
pip install -r requirements.txt
streamlit run app.py
```
