# Credit Card Default Risk Prediction (ANN)

A Streamlit web app that predicts whether a credit card customer will default on next month's payment, using an Artificial Neural Network built with TensorFlow/Keras.

## Problem Statement
Banks lose money when customers fail to repay their dues. This project identifies high-risk customers in advance. It is a **binary classification** problem:

- `1` = Default
- `0` = No Default

## Dataset
- 30,000 customer records
- Inputs: credit limit, sex, education, marriage, age, repayment status, bill amounts and payment amounts
- Target: `default` (about 22% are defaulters)

## Workflow
1. Exploratory data analysis
2. Removed `ID` and duplicate rows, cleaned unknown categories
3. One-hot encoding of categorical columns
4. Train, validation and test split
5. Feature scaling with `StandardScaler`
6. ANN training with EarlyStopping and ModelCheckpoint
7. Experiments with dropout, activations, layers, neurons, batch size and epochs

## Model
- Two hidden layers (32 and 16 neurons, `tanh`)
- Output layer: 1 neuron, `sigmoid`
- Optimizer: Adam
- Loss: binary cross-entropy
- Decision threshold: 0.26 (tuned on validation data)

## Test Performance
| Metric | Score |
|---|---|
| Accuracy | 0.781 |
| Precision | 0.504 |
| Recall | 0.570 |
| F1-score | 0.535 |
| ROC AUC | 0.770 |

## Project Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit application |
| `ann_model.keras` | Trained ANN model |
| `scaler.pkl` | Fitted scaler |
| `preprocess.pkl` | Feature order and threshold |
| `requirements.txt` | Python dependencies |

## Run Locally
Requires Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
The model misses about 43% of defaulters. It is a learning project and should not be used alone for real lending decisions.
