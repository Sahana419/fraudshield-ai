# Dataset Directory

Place the PaySim dataset file here as:

```
data/transactions.csv
```

Expected columns:
`step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `isFraud`

> Note: `app.py` does not require `data/transactions.csv` at startup. It only loads pre-trained artifacts from `models/`. Training should be executed in Google Colab via `src/colab_train.py`.
