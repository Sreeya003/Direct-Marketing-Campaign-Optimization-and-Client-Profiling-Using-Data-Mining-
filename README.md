# Direct Marketing Campaign Optimization and Client Profiling Using Data Mining

![R](https://img.shields.io/badge/Language-R-276DC3?logo=r&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![Data Mining](https://img.shields.io/badge/Data%20Mining-Analytics-success)
![License](https://img.shields.io/badge/License-MIT-blue)

## Project Overview

Traditional bank marketing campaigns involve extensive customer outreach, often resulting in low conversion rates and inefficient resource allocation.

This project develops a comprehensive data mining framework to understand customer behavior, predict term-deposit subscriptions, identify meaningful customer segments, and support targeted marketing strategies.

Using 45,211 historical bank marketing records, the study integrates exploratory data analysis, dimensionality reduction, customer segmentation, association rule mining, supervised classification, and cumulative gains and lift analysis.

The project extends beyond predictive modeling by investigating how individual subscription scores can support customer prioritization under limited marketing resources.

---

## Research Objectives

- Identify demographic, financial, and campaign-related factors associated with customer subscriptions.
- Examine numerical relationships and dimensionality reduction using PCA.
- Identify meaningful customer segments using K-Means clustering.
- Discover subscription patterns through Apriori association rule mining.
- Compare classification algorithms under original and oversampled training conditions.
- Optimize classification thresholds for imbalanced data.
- Develop a customer prioritization strategy using cumulative gains and lift analysis.

---

## Dataset

The project uses the publicly available Bank Marketing dataset from the UCI Machine Learning Repository, containing historical telephone marketing records from a Portuguese banking institution.

**Dataset Source:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)

| Attribute | Description |
|---|---|
| Dataset | Bank Marketing |
| File | `bank-full.csv` |
| Observations | 45,211 |
| Independent Variables | 16 |
| Numerical Predictors | 7 |
| Categorical Predictors | 9 |
| Target Variable | Term-deposit subscription |
| Subscribers | 5,289 (11.7%) |
| Non-subscribers | 39,922 (88.3%) |
| Problem Type | Imbalanced Binary Classification |

The dataset includes four major feature categories:

- **Demographics:** Age, occupation, marital status, and education.
- **Financial Profile:** Account balance, credit default, housing loan, and personal loan.
- **Current Campaign:** Contact method, month, day, duration, and contact frequency.
- **Previous Campaign:** Previous contacts, contact recency, and campaign outcome.

---

## Technologies and Tools

| Category | Tools and Technologies |
|---|---|
| Programming Language | R |
| Development Environment | RStudio |
| Data Manipulation | dplyr, tidyr, tibble |
| Data Visualization | ggplot2, corrplot |
| Dimensionality Reduction | PCA, prcomp |
| Customer Segmentation | K-Means, cluster |
| Association Rule Mining | Apriori, arules |
| Classification | C50, e1071, class, MASS |
| Model Validation | caret |
| Performance Evaluation | PRROC, caret |
| Reporting | R Markdown, knitr |

---

## Project Methodology

```mermaid
flowchart TD
    A[Raw Bank Marketing Data] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Feature Engineering]
    C --> D[Principal Component Analysis]
    C --> E[K-Means Clustering]
    C --> F[Stratified Data Partitioning]
    F --> G[Apriori Association Rule Mining]
    F --> H[Original Training Data]
    F --> I[Oversampled Training Data]
    H --> J[Classification Models]
    I --> J
    J --> K[Validation and Threshold Optimization]
    K --> L[Held-Out Test Evaluation]
    L --> M[Cumulative Gains and Lift Analysis]
    M --> N[Marketing Recommendations]
```

### 1. Exploratory Data Analysis

Conducted exploratory analysis to investigate:

- Customer subscription distribution.
- Demographic and financial characteristics.
- Subscription rates across occupations and months.
- Previous campaign outcomes.
- Campaign contact frequency.
- Correlations among numerical variables.

### 2. Data Preprocessing and Feature Engineering

- Assessed missing values, duplicate records, and unknown categories.
- Distinguished customers with no previous campaign from customers with unknown previous outcomes.
- Engineered campaign-history and contact-recency features.
- Excluded call duration from predictive modeling to reduce information leakage.
- Applied categorical encoding and standardization for KNN and LDA.
- Retained all 45,211 observations.

### 3. Principal Component Analysis

Applied PCA to seven standardized numerical variables to investigate underlying relationships and dimensionality reduction.

### 4. K-Means Clustering

Developed customer segments using age, account balance, current campaign contacts, and previous campaign contacts.

The number of clusters was evaluated using the elbow method and silhouette analysis.

### 5. Apriori Association Rule Mining

Identified combinations of customer characteristics associated with successful subscriptions using:

- Minimum support: 0.5%
- Minimum confidence: 20%
- Maximum rule length: 4
- Consequent: Subscription = Yes

### 6. Predictive Classification

Implemented four supervised classification algorithms:

| Algorithm | Modeling Approach |
|---|---|
| C5.0 | Boosted decision trees |
| Naive Bayes | Probabilistic classification |
| K-Nearest Neighbors | Distance-based classification |
| Linear Discriminant Analysis | Statistical classification |

Each algorithm was trained using both original and randomly oversampled training datasets, resulting in eight model configurations.

---

## Experimental Design

### Data Partitioning

| Dataset | Proportion | Observations |
|---|---:|---:|
| Training | 70% | 31,649 |
| Validation | 15% | 6,781 |
| Testing | 15% | 6,781 |

Stratified sampling was used to preserve the original class distribution across all partitions.

### Class Imbalance Treatment

Random oversampling was applied exclusively to the training data.

| Training Distribution | Original | Oversampled |
|---|---:|---:|
| Non-subscribers | 27,946 | 27,946 |
| Subscriber Rows | 3,703 | 13,973 |
| Total Records | 31,649 | 41,919 |
| Subscriber Representation | 11.7% | 33.3% |

### Hyperparameter Tuning

| Model / Method | Parameter | Selected Configuration |
|---|---|---|
| PCA | Components retaining 90% variance | 6 |
| K-Means | Number of clusters | 5 |
| C5.0 | Boosting trials specified | 10 |
| KNN - Original | Number of neighbors | 5 |
| KNN - Oversampled | Number of neighbors | 21 |
| Classification Threshold | Validation F1 maximization | 0.17 |

KNN hyperparameters were selected using five-fold cross-validation. Classification thresholds were evaluated from 0 to 1 in increments of 0.01 using validation data.

---

## Key Findings

### Exploratory Data Analysis

| Customer or Campaign Characteristic | Subscription Rate |
|---|---:|
| Previous Campaign Success | 64.7% |
| March Contacts | 52.0% |
| Students | 28.7% |
| Retired Customers | 22.8% |
| Single Campaign Contact | 14.6% |
| Overall Subscription Rate | 11.7% |
| Blue-Collar Workers | 7.3% |
| May Contacts | 6.7% |
| Eleven or More Campaign Contacts | 3.9% |

Previous campaign success emerged as a particularly strong indicator of historical subscription behavior.

These findings represent observed associations rather than causal relationships.

### Principal Component Analysis

- Analyzed seven standardized numerical variables.
- The first two principal components explained 38.1% of total variance.
- Six components were required to retain 92.3% of variance.
- Limited dimensionality reduction supported retaining the original predictors for classification.

### Customer Segmentation

K-Means identified five customer segments with an average silhouette score of 0.394.

| Customer Segment | Subscription Rate |
|---|---:|
| More Prior Campaign Contacts | 25.6% |
| Higher Account Balance | 14.8% |
| Older Customers | 11.6% |
| Younger Customers | 11.3% |
| More Current Campaign Contacts | 4.3% |

The segments revealed meaningful differences in observed subscription behavior, although their moderate overlap limits their use as strict targeting rules.

### Association Rule Mining

Apriori identified 179 retained non-redundant association rules.

The strongest association rule was:

**Married + No Housing Loan + Previous Campaign Success → Subscription**

| Metric | Result |
|---|---:|
| Confidence | 71.1% |
| Lift | 6.07x |

Previous campaign success appeared in all 15 highest-lift rules, highlighting the importance of historical customer engagement.

---

## Classification Model Performance

All eight configurations were evaluated on held-out test data using their respective validation-selected classification thresholds.

| Algorithm | Original F1 | Oversampled F1 | Original PR-AUC | Oversampled PR-AUC |
|---|---:|---:|---:|---:|
| **C5.0** | **46.7%** | 40.5% | **43.2%** | 37.0% |
| Naive Bayes | 35.3% | 34.5% | 29.1% | 28.7% |
| KNN | 38.7% | 38.8% | 31.6% | 34.6% |
| LDA | 42.6% | 41.9% | 38.1% | 38.1% |

### Best-Performing Model: C5.0

C5.0 trained on the original dataset achieved the highest validation F1-score among the evaluated configurations.

| Evaluation Metric | Performance |
|---|---:|
| Validation F1-Score | 49.8% |
| Test F1-Score | 46.7% |
| Test PR-AUC | 43.2% |
| Accuracy | 85.4% |
| Precision | 40.8% |
| Recall | 54.6% |
| Specificity | 89.5% |
| Balanced Accuracy | 72.1% |
| Selected Threshold | 0.17 |

The model achieved a PR-AUC approximately 3.7 times the random-ranking baseline of 11.7%.

### Confusion Matrix

| | Actual No | Actual Yes |
|---|---:|---:|
| Predicted No | 5,360 | 360 |
| Predicted Yes | 628 | 433 |

---

## Classification Threshold Optimization

Classification thresholds were optimized using validation F1-scores to improve minority-class identification.

| Metric | Default Threshold (0.50) | Optimized Threshold (0.17) |
|---|---:|---:|
| Precision | 59.0% | 40.8% |
| Recall | 24.5% | **54.6%** |
| F1-Score | 34.6% | **46.7%** |
| Flagged Records | 329 | 1,061 |
| Subscribers Identified | 194 | **433** |

Threshold optimization resulted in:

- A 30.1 percentage-point increase in recall.
- A 12.1 percentage-point increase in F1-score.
- Identification of 239 additional historical subscribers.

The improved subscriber coverage came at the cost of additional false-positive predictions.

---

## Model Interpretability

Permutation feature importance was applied to the original-data C5.0 model to evaluate the predictive contribution of individual variables.

The three most influential predictors were:

1. Contact month
2. Contact communication method
3. Previous campaign status

Feature importance was measured using the average decrease in validation PR-AUC following ten random permutations of each predictor.

---

## Marketing Campaign Optimization

Cumulative gains and lift analysis were used to evaluate the effectiveness of model-based customer ranking under different contact budgets.

| Contact Budget | Customer Records | Historical Subscribers Captured | Cumulative Lift |
|---|---:|---:|---:|
| 10% | 678 | 43.0% | 4.30x |
| **20%** | **1,356** | **60.7%** | **3.03x** |
| 30% | 2,034 | 68.7% | 2.29x |
| 50% | 3,390 | 79.0% | 1.58x |

### Key Business Finding

Selecting the top 20% of ranked customer records captured approximately 481 of the 793 historical subscribers, compared with approximately 159 expected under random targeting.

This represents a **3.03x cumulative lift under the same contact budget**.

These results demonstrate historical targeting efficiency rather than guaranteed future campaign improvements.

---

## Pre-Contact Sensitivity Analysis

A separate C5.0 model was evaluated after removing current-campaign variables that may not be available before customer contact.

| Metric | Observed-Campaign Model | Pre-Contact Model |
|---|---:|---:|
| Predictors | 15 | 11 |
| Validation F1 | 49.8% | 42.1% |
| Validation PR-AUC | 44.9% | 38.7% |

The comparison highlights the importance of verifying feature availability before deploying predictive models for first-contact targeting.

---

## Business Recommendations

- Prioritize customers using individual subscription scores rather than relying exclusively on demographic segments.
- Incorporate previous campaign history into customer profiling.
- Use association rules to understand customer characteristics rather than establish rigid exclusion criteria.
- Verify that all predictive features are available at the intended prediction time.
- Conduct a randomized marketing pilot comparing model-ranked and random outreach under equal contact budgets.

---

## Limitations

- Historical data from a single Portuguese banking institution.
- Significant class imbalance.
- Moderate overlap between customer segments.
- Limited hyperparameter search across certain classifiers.
- Potential differences between historical and future customer behavior.
- Absence of actual marketing cost and subscription profitability information.
- Lack of independently calibrated subscription probabilities.
- Retrospective targeting results require prospective validation.

---

## Future Work

- Evaluate additional models such as Logistic Regression, Random Forest, XGBoost, and neural networks.
- Perform broader hyperparameter optimization.
- Investigate probability calibration and cost-sensitive classification.
- Validate models using chronological data partitions.
- Incorporate customer lifetime value and marketing costs.
- Conduct prospective randomized campaign experiments.

---

## Repository Structure

```text
.
├── ASDS6303_Bank_Marketing_Grp-3.R
├── ASDS6303_Bank_Marketing_Report_Grp-3.docx
├── LICENSE
└── README.md
```

| File | Description |
|---|---|
| [R Code](ASDS6303_Bank_Marketing_Grp-3.R) | Complete data mining and predictive modeling implementation |
| [Project Report](ASDS6303_Bank_Marketing_Report_Grp-3.docx) | Detailed methodology, statistical analysis, visualizations, and conclusions |
| LICENSE | MIT License |
| README.md | Project overview and documentation |

---

## Getting Started

### Prerequisites

- R
- RStudio
- UCI Bank Marketing dataset

### Install Required Packages

```r
install.packages(c(
  "MASS",
  "dplyr",
  "tidyr",
  "ggplot2",
  "caret",
  "e1071",
  "class",
  "C50",
  "corrplot",
  "cluster",
  "knitr",
  "PRROC",
  "scales",
  "tibble",
  "arules"
))
```

### Run the Project

1. Download or clone this repository.
2. Download `bank-full.csv` from the UCI Machine Learning Repository.
3. Place the dataset in the project directory.
4. Open the R script in RStudio.
5. Set the working directory to the project folder.
6. Run the analysis sequentially to reproduce the results.

```r
source("ASDS6303_Bank_Marketing_Grp-3.R")
```

A fixed random seed is used in the original analysis workflow to support reproducibility.

---

## Skills Demonstrated

- Statistical Data Analysis
- Exploratory Data Analysis
- Feature Engineering
- Data Mining
- Supervised Machine Learning
- Unsupervised Machine Learning
- Customer Segmentation
- Association Rule Mining
- Hyperparameter Tuning
- Imbalanced Classification
- Model Interpretability
- Predictive Analytics
- Marketing Analytics
- Data Visualization
- Business Decision Analysis

---

## Project Contributors

- Krina Narendra Moradiya
- Venkata Satya Sreeya Chandrapati
- Harshith Sai Kona

**University:** The University of Texas at Arlington

**Course:** ASDS 6303 – Data Mining with Information Visualization

**Semester:** Fall 2026

---

## References

1. UCI Machine Learning Repository. [Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

2. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. [DOI](https://doi.org/10.1016/j.dss.2014.03.001).

3. Comprehensive R Archive Network. [R Package Documentation](https://cran.r-project.org/).

4. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. [DOI](https://doi.org/10.1371/journal.pone.0118432).

---

## License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

*Developed as part of the Master of Science in Applied Statistics and Data Science program at The University of Texas at Arlington.*
