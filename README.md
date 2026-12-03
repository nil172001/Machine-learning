# Machine Learning: Los Angeles Ozone Data Analysis

Course projects for **02450 Introduction to Machine Learning and Data Mining** at the Technical University of Denmark (DTU). The projects analyse the **Los Angeles ozone dataset** in Python, from exploratory analysis to regularised regression.

## Project 1: Exploratory analysis (`project.py`)

- Descriptive statistics of every feature.
- Histograms of the feature distributions.
- Correlation matrix (heatmap) between the variables.
- Box plots to detect outliers.
- **Principal Component Analysis (PCA)** on standardised data, with the explained variance per component.
- **Generalised Additive Models (GAM)** with `pygam` to study non-linear relationships with ozone.

## Project 2: Regularised regression (`Project2.py`)

- **Ridge regression** to predict ozone levels, with features standardised inside a scikit-learn pipeline.
- **10-fold cross-validation** to estimate the generalisation error.
- Search over 20 values of the regularisation strength λ (from 10⁻⁴ to 10⁴, log scale), with a plot of the generalisation error against λ to choose the best value.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn pygam
python project.py
python Project2.py
```

The dataset is not included in the repository. Download the Los Angeles ozone data (`LAozone.data`) and place it in the project folder before running the scripts.

## Tools

Python, pandas, NumPy, scikit-learn, pyGAM, Matplotlib, seaborn.

## Author

Nil Mataró i Llobet, MSc in Autonomous Systems, DTU.
