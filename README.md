# 🌾 Crop Recommendation Agent

An AI agent that recommends the optimal crop to grow based on soil composition and 
climate conditions — built to support **SDG 2 (Zero Hunger)** by helping farmers and 
agricultural advisors make data-driven planting decisions.

## Problem Statement

Choosing the right crop for a given plot of land depends on multiple interacting 
factors — soil nutrient levels (N, P, K), pH, temperature, humidity, and rainfall. 
Farmers often rely on traditional knowledge or single-factor heuristics, which can 
lead to suboptimal yields. This project uses machine learning to recommend the best 
crop based on the full combination of these factors.

## Dataset

**Source:** [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) (Kaggle)

- 2,200 samples
- 7 numeric features: Nitrogen (N), Phosphorus (P), Potassium (K), Temperature, 
  Humidity, pH, Rainfall
- Target: 22 crop types (rice, maize, chickpea, banana, mango, cotton, etc.)

## Methodology

1. Loaded and explored the dataset (no missing values, well-balanced classes)
2. Split data into train/test sets (80/20, stratified by crop type)
3. Scaled features using StandardScaler (for distance-based models)
4. Trained and compared 5 classification models:
   - Random Forest
   - Decision Tree
   - K-Nearest Neighbors (KNN)
   - Naive Bayes
   - Support Vector Machine (SVM)
5. Evaluated using Accuracy and Macro F1-score
6. Analyzed feature importance using Random Forest

## Results

| Model          | Accuracy | F1 (macro) |
|----------------|----------|------------|
| Random Forest  | 0.9955   | 0.9955     |
| Naive Bayes    | 0.9955   | 0.9954     |
| SVM            | 0.9841   | 0.9840     |
| KNN            | 0.9795   | 0.9793     |
| Decision Tree  | 0.9795   | 0.9794     |

**Best model:** Random Forest (99.55% accuracy)

### Feature Importance (Random Forest)

Rainfall, humidity, and potassium were the strongest predictors of crop suitability — 
suggesting that climate and water-related factors play a larger role than soil 
nutrients alone in determining ideal crop choice.

## Streamlit App

An interactive app lets users input soil/climate values via sliders and instantly 
get a crop recommendation, model confidence scores, and a comparison across all 
trained models.

### Running locally

```bash
pip install -r requirements.txt
python train_models.py   # trains models and saves trained_models.pkl
streamlit run app.py
```

## Project Structure

```
crop_project/
├── Crop_recommendation.csv   # dataset
├── train_models.py           # training & evaluation script
├── app.py                     # Streamlit demo app
├── trained_models.pkl         # saved models (generated)
├── model_comparison.csv       # results table (generated)
├── *.png                       # generated charts
└── requirements.txt
```

## Future Improvements

- Add a map-based interface for region-specific recommendations
- Incorporate soil type and irrigation availability as additional features
- Extend to fertilizer recommendation based on predicted crop
