# Credit Risk Predictor

Random Forest model that predicts **Low Risk** or **High Risk** from age, income, and loan amount.

Built from the training notebook using credit-risk and German credit datasets. Available as both a **Flask** app and a **Streamlit** app.

## Features used

- Age
- Income
- Loan amount
- Loan-to-income ratio
- Income per age

## Setup

From this folder:

```bash
cd D:\pythonAI
venv\Scripts\activate
pip install -r requirements.txt
cd project
python credit_model.py
```

`python credit_model.py` trains the model and saves it to `models/credit_risk_model.joblib`.

## Run Flask

```bash
cd D:\pythonAI\project
python flask_app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000)

JSON API:

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d "{\"age\":25,\"income\":40000,\"loan_amount\":20000}"
```

## Run Streamlit

```bash
cd D:\pythonAI\project
streamlit run streamlit_app.py
```

## Project files

| File | Purpose |
|---|---|
| `credit_model.py` | Load data, train, save, and predict |
| `flask_app.py` | Flask website + `/api/predict` |
| `streamlit_app.py` | Streamlit UI |
| `templates/index.html` | Flask form page |
| `Untitled.ipynb` | Training notebook |
| `datset/` | Credit risk and German credit CSVs |
| `models/credit_risk_model.joblib` | Saved model (created after training) |
| `datsets_links.txt` | Dataset source links |

## Datasets

- [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- [German Credit Data](https://www.kaggle.com/datasets/uciml/german-credit)
