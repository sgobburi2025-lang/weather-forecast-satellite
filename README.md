
# Weather Forecast from Satellite Imager

## Course
CAP6415 - Computer Vision

## Project Overview
This project aims to predict rainfall amounts using machine learning for the Kaggle Weather Forecast from Satellite Imager competition.

## Dataset
The competition provides three CSV files:
- train.csv
- test.csv
- sample-solution.csv

Download the dataset from Kaggle and place the files inside a folder named data within the project directory.

## Methodology
- Data preprocessing
- Feature extraction from image filenames
- Log transformation of rainfall values
- Histogram Gradient Boosting Regression
- Nonnegative rainfall prediction
- CSV submission generation

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn

## Model
HistGradientBoostingRegressor is used to predict rainfall amounts. The random seed is set to 42 for reproducibility.

## Installation

pip install -r requirements.txt

## Execution

python train.py

## Output
The script generates submission.csv for the Kaggle competition.

## Evaluation
The model and its leaderboard performance are pending verification.

## Limitations
The current approach uses filename metadata rather than actual satellite image pixels.

## Conclusion
This project explores machine learning techniques for rainfall prediction and provides a starting point for further improvements.
