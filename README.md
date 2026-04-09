# Monsoon ML: Indian Rainfall Predictor

Welcome to the Monsoon ML project. This repository contains an end-to-end Machine Learning pipeline built to predict monthly rainfall across 36 distinct meteorological subdivisions in India.

I started this project to explore how accurately we can forecast the Indian Monsoon using modern ML algorithms. What began as a simple data script evolved into a full pipeline—from synthetic data generation based on decades of real climatology patterns, to a production-ready Streamlit web application. 

If you are interested in climate technology, tabular data forecasting, or want to explore a uniquely styled Streamlit dashboard, this repository provides a complete reference implementation.

---

## Features

- **End-to-End Pipeline**: Includes clean, modular scripts for data generation, feature engineering, and model training.
- **Advanced Feature Engineering**: Employs rolling statistical means, lag features (T-1, T-2, T-3 months), seasonal Fourier transformations (sine/cosine for cyclical months), and baseline climatology deviations.
- **Ensemble ML Engine**: Trained on RandomForestRegressor and XGBoost. The models capture complex non-linear monsoon patterns and routinely hit solid R-squared validation scores.
- **Premium UI Dashboard**: Built with Streamlit and heavily customized to resemble an advanced control room layout. Key elements include:
  - A frosted-glass UI aesthetic leveraging custom CSS.
  - An interactive map charting Indian Subdivisions.
  - A dynamic feature-importance visualizer.
  - Smooth, lightweight CSS-only background animations.

---

## Tech Stack

- **Data Wrangling**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost
- **Web Dashboard**: streamlit, streamlit-folium
- **Visualizations**: plotly, matplotlib, folium

---

## How to Run It Locally

### 1. Prerequisites
Ensure you have Python 3.9+ installed. Using a virtual environment is highly recommended.

```bash
# Clone the repository
git clone https://github.com/yourusername/monsoon-ml.git
cd monsoon-ml

# Install dependencies
pip install -r requirements.txt
```
*(If you do not have a requirements.txt, you can install the packages manually: `pip install pandas numpy scikit-learn xgboost streamlit plotly folium streamlit-folium`)*

### 2. Execute the Data Pipeline
The dataset must be generated and the models trained before running the frontend application. The pipeline is fully modular. Run the following scripts in order:

```bash
# 1. Generate the base historical dataset (1901-2024 patterns)
python data_generator.py

# 2. Add rolling means, seasonal encodings, and lag features
python feature_engineering.py

# 3. Train the RandomForest and XGBoost ensemble
python train_models.py
```
*(Note: You can skip the individual scripts and simply run `python run_pipeline.py` to orchestrate the entire process.)*

### 3. Launch the Application
Once the `models/best_model.pkl` file is successfully generated in your directory, you can start the application.

```bash
streamlit run app.py
```

The application will launch in your default web browser at `http://localhost:8501`.

---

## Project Structure

```text
RAINFALL PREDICTION/
│
├── data_generator.py       # Seeds 100+ years of synthetic subdivision rainfall data
├── feature_engineering.py  # Calculates lags, standard deviations, and climatology
├── train_models.py         # The core engine - uses GridSearchCV to tune ML models 
├── retrain_final.py        # An advanced script to squeeze out maximum model performance
├── run_pipeline.py         # Master orchestration script
├── app.py                  # The Streamlit frontend application
│
├── data/                   # Data directory containing generated CSVs
├── models/                 # Cached PKL files (LabelEncoders, trained ML models)
└── charts/                 # Auto-generated performance metric graphs
```

## Contributing
I am always open to improvements. If you can push the R-squared score higher using advanced tuning or deep learning concepts like LSTMs, feel free to open a Pull Request.

Built in India. Please open an issue if you encounter any bugs or have questions about the implementation.
