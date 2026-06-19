# Crop-Recommendation

Predicts the **most suitable crop to grow** based on soil nutrients and weather conditions.  
End-to-end ML pipeline: EDA → Preprocessing → Baseline → Model Selection → Tuning → Inference.

---

## Project Overview

Given soil composition (N, P, K) and environmental conditions (temperature, humidity, pH, rainfall), the model recommends the best crop to plant. The best model — a tuned **Random Forest Classifier** — is selected via stratified cross-validation and optimized with GridSearchCV across 22 crop categories.

---

## Workflow

```
EDA → Preprocessing → Baseline Model → CV Model Selection → GridSearchCV Tuning → Final Evaluation → Inference
```

---

## Dataset

**Crop Recommendation Dataset** — 2,200 samples, 22 crop categories, fully balanced.

| Feature | Description |
|---|---|
| `N` | Nitrogen ratio in soil |
| `P` | Phosphorous ratio in soil |
| `K` | Potassium ratio in soil |
| `temperature` | Temperature (°C) |
| `humidity` | Relative humidity (%) |
| `ph` | pH value of soil |
| `rainfall` | Rainfall (mm) |
| `label` | **Target** — recommended crop |

**Crops covered:** rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee

---

## Pipeline

### Preprocessing
- No missing values or duplicates found
- **Numerical:** Median imputation → Standard Scaling
- Label encoding applied to target
- Built with `sklearn.Pipeline` to prevent data leakage

### Models Compared (5-Fold Stratified CV)
| Model | CV Accuracy |
|---|---|
| Logistic Regression | — |
| Gradient Boosting | — |
| **Random Forest** | **Best (~99.3%)** |

### Tuned Hyperparameters (GridSearchCV)
```python
{
  'n_estimators': 200,
  'max_features': 'sqrt',
  'max_depth': None,
  'min_samples_split': 5,
  'min_samples_leaf': 1
}
```

---

## Results

| Split | Accuracy | F1 (Weighted) |
|---|---|---|
| Train | — | — |
| **Test** | — | — |

> Fill in your actual metric values after running the notebook.

---

## Quickstart

```bash
git clone https://github.com/<your-username>/crop-recommendation-system.git
cd crop-recommendation-system
pip install -r requirements.txt
```

Open `crop_recommendation.ipynb` in Jupyter or Google Colab and run all cells.

---

## Inference Example

```python
recommend_crop(
    model=rf_best,
    encoder=le,
    N=60, P=55, K=44,
    temperature=23.0,
    humidity=82.3,
    ph=7.84,
    rainfall=263.9
)
# Output: Recommended Crop: rice | Confidence: 99.xx%
```

---

## 🛠 Tech Stack

Python | Scikit-learn | Numpy | Pandas | Matplotlib | Seaborn

---

