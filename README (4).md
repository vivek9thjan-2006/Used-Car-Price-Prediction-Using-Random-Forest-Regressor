# Used Car Price Prediction Using Random Forest Regressor

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project estimates the fair listing price (`selling_price`) of a used car in India from its attributes, usage history and mechanical specifications. A **Random Forest Regressor** provides a data-driven benchmark to reduce overpricing and underpricing.

---

## 📂 Project Structure

```
Used-Car-Price-Prediction-Random-Forest/
│
├── Used_Car_Price_Prediction_Random_Forest.ipynb   <- EDA, modelling, explainability, inference
├── cardekho_imputated.csv                          <- 15,411 listings x 14 columns
├── .gitignore
├── requirements.txt
└── README.md
```

Running the notebook creates `car_price_pipeline.pkl` (about 92 MB). It is not committed.

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Open the notebook, then run all cells
jupyter notebook Used_Car_Price_Prediction_Random_Forest.ipynb
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🔬 Method
- 80/20 train/test split (`random_state=42`).
- Target encoding for `brand` and `model`, one-hot encoding for other categories, fitted inside the pipeline.
- Seven models compared with 5-fold cross-validation, plus a raw versus log target check.
- Randomised search (12 combinations, 3-fold CV).
- Explainability with impurity importance, permutation importance, SHAP and partial dependence.

---

## 📊 Key Results

### Cross-validation (training data)
| Model | R² | MAE (₹) | RMSE (₹) |
|-------|----|---------|----------|
| **Random Forest (raw target)** | **0.8871** | **97,994** | **298,547** |
| Random Forest (log target) | 0.8482 | 99,383 | 345,820 |
| Decision Tree | 0.8390 | 127,291 | 358,689 |
| KNN | 0.8314 | 110,160 | 365,668 |
| Linear Regression | 0.7773 | 132,750 | 420,574 |
| Ridge | 0.7773 | 132,736 | 420,585 |
| Lasso | 0.7739 | 133,120 | 424,136 |

### Tuned model on the held-out test set
| R² | MAE (₹) | RMSE (₹) | MAPE | Median error |
|----|---------|----------|------|--------------|
| 0.945 | 95,487 | 203,798 | 13.24% | 9.51% |

About 80% of test predictions are within ±20% of the listed price.

---

## 🔍 Key Insights
- `max_power` is the strongest price driver, followed by vehicle age and model.
- Tuning gave only a very small gain over the baseline forest.

## ⚠️ Limitations
- Listing prices, not final sale prices.
- No condition, ownership, city or sale date information.
- Duplicate rows were kept; 52 of 3,083 test rows also appear in training, so test scores may be slightly optimistic.

## 🚀 Future Work
Gradient boosting models, richer features and a web app.
