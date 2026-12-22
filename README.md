# Credit Card Default Risk Prediction (ANN)

Binary classification: predicts whether a credit card customer will default next month.

- Model: Keras ANN (two hidden layers, tanh), threshold tuned on validation data
- Test ROC AUC 0.770, recall 0.57, precision 0.50, F1 0.53, accuracy 0.78

## Run
    pip install -r requirements.txt
    streamlit run app.py
