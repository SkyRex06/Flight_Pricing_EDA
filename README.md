# Flight Pricing EDA

A clean, structured exploratory data analysis (EDA) pipeline for flight pricing data, organized in a Jupyter Notebook and a source data file.

---

## Table of Contents
1. [Project Overview](#project-overview)  
2. [Files Included](#files-included)  
3. [Key Analysis Steps](#key-analysis-steps)  
4. [Setup & Dependencies](#setup--dependencies)  
---

## Project Overview

This repository hosts an exploratory data analysis aiming to uncover patterns and factors that influence flight prices. The EDA is conducted through a Jupyter Notebook and relies on the provided dataset to draw insights and prepare for potential predictive modeling.

---

## Files Included

- **`Data_Train.xlsx`** – The dataset used for analysis, containing flight pricing and related features.  
- **`Flight.ipynb`** – Jupyter Notebook where all analysis tasks are performed.  
- **`README.md`** – This documentation file.

---

## Key Analysis Steps

1. **Load the Data** – Import the dataset from `Data_Train.xlsx` into a DataFrame.  
2. **Data Cleaning** – Identify and handle missing or anomalous values.  
3. **Feature Exploration** – Analyze key variables such as origin/destination, airline, date, duration, and price.  
4. **Data Visualization** – Generate plots:
   - Flight price distribution  
   - Price trends over time  
   - Price comparisons across airlines or routes  
5. **Correlation Analysis** – Determine relationships between predictors and price.  
6. **Initial Insights** – Document observations that can guide further modeling or deeper analysis.

---

## Setup & Dependencies

Recommended environment:

- **Python 3.7+**  
- **Jupyter Notebook**

Dependencies:

```text
pandas
numpy
matplotlib
seaborn
openpyxl
