# Exploratory Machine Learning for Predicting Monthly Suspected Rabies Cases

## Project Overview

This project explores the use of machine learning to analyse historical rabies surveillance data and predict monthly suspected rabies cases across wards in Tanzania.

The study uses historical outbreak observations to investigate temporal patterns and compare the predictive performance of different machine learning models.

## Dataset

The project uses the rabies dataset from a Lacuna Fund-supported research project.

**Dataset source:** [Zenodo – Machine Learning Dataset for Rabies Diagnosis and Outbreak Prediction](https://zenodo.org/records/10068758)

The downloaded dataset includes animal, patient and outbreak records.

## Objectives

- Explore historical suspected rabies cases.
- Examine monthly outbreak patterns and differences between wards.
- Prepare historical observations for monthly prediction.
- Train and compare Linear Regression, Random Forest and Poisson Regression.
- Evaluate model performance using MAE, RMSE and R².

## Methodology

1. Dataset inspection and cleaning.
2. Exploratory data analysis and visualization.
3. Date extraction and preparation of ward-month observations.
4. Creation of previous-month (lagged) predictor variables.
5. Chronological training and testing split.
6. Model training and comparison.
7. Evaluation and visualization of predictions.

## Main Findings

The final modelling dataset contained 490 usable observations.

Random Forest achieved the lowest RMSE (3.701) and highest R² (0.044) among the three machine learning models. However, the low R² values indicate limited predictive performance. The results are exploratory and should not be interpreted as a validated operational forecasting system.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- ReportLab

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Obtain the dataset from the Zenodo source above, subject to its licence.
4. Place the required CSV and Excel files in the `data` folder.
5. Run:

   `python main.py`

## Limitations

The study uses historical suspected cases and has limited observations after temporal filtering. Missing months and variables with unclear definitions may affect model performance. Further validation and additional data are required before practical deployment.

## Author

**Victor Wahome Murimi**

Bachelor of Science in Geomatics Engineering and Geospatial Information Systems

Dedan Kimathi University of Technology

Registration Number: E031-01-1442/2023