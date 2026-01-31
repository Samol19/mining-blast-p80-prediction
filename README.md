# Mining Fragmentation Prediction (P80)

This project implements a Machine Learning solution to predict the P80 fragmentation size in open-pit mining operations. The system utilizes blast design parameters and geological data to optimize downstream comminution processes.

The development follows the **CRISP-DM** methodology (Cross-Industry Standard Process for Data Mining).

## Project Architecture

The solution is built using Python and structured into three main stages:
1.  **Data Analysis (EDA):** Statistical validation and correlation analysis of mining variables.
2.  **Feature Engineering:** Geological complexity processing and categorical variable encoding.
3.  **Modeling:** Implementation of a Random Forest Regressor algorithm with Hyperparameter Tuning.

**Tech Stack:**
* **Core:** Python 3.10+
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Random Forest, RFE, GridSearch)
* **Deployment:** Streamlit

## Project Structure

```text
mining-p80-predictor/
├── data/
│   ├── raw/                # Original datasets (CSV)
│   └── processed/          # Cleaned and feature-engineered data
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb    # EDA and Data Quality
│   ├── 02_preprocessing.ipynb             # Cleaning and Transformation
│   └── 03_model_and_evaluation.ipynb        # Training and Serialization
├── models/                 # Serialized models (.pkl) and metadata
├── app/
│   └── demo_app.py    # Interactive web interface
├── requirements.txt        # Project dependencies
└── README.md               # Documentation