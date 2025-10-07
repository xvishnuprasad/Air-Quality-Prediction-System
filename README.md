# 🌍 Air Quality Prediction System

A comprehensive machine learning project for predicting PM2.5 air pollution levels using multiple advanced algorithms including Deep Learning (LSTM), ensemble methods, and traditional ML approaches.

![Alt Text](model_comparison_scatter.png)
![Alt Text](lstm_training_history.png)
![Alt Text](model_metrics_comparison.png)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Models Implemented](#models-implemented)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [License](#license)

## 🎯 Overview

This project implements **four different machine learning models** to predict PM2.5 (fine particulate matter) concentrations in the air, a critical indicator of air quality. The system includes comprehensive data preprocessing, feature engineering, model training, evaluation, and visualization components.

Air quality prediction is crucial for:
- 🏥 Public health warnings
- 🌆 Urban planning decisions
- 🏭 Environmental policy making
- 📊 Climate research

## ✨ Features

- 🔄 **Complete Data Pipeline**: Automated data loading, cleaning, and preprocessing
- 🧠 **4 Machine Learning Models**: Linear Regression, Random Forest, LSTM (Deep Learning), XGBoost
- 📊 **Comprehensive Visualizations**: Training curves, scatter plots, and performance comparisons
- 🎯 **Feature Engineering**: Automatic encoding, ratio calculations, and quality metrics
- 📈 **Performance Metrics**: R² Score, RMSE, MAE for all models
- 🌟 **Feature Importance Analysis**: Identifies key factors affecting air quality
- 🖼️ **Publication-Ready Graphs**: High-resolution PNG outputs

## 🤖 Models Implemented

### 1. Linear Regression
- **Type**: Baseline Statistical Model
- **Use Case**: Fast predictions and baseline performance
- **Advantages**: Simple, interpretable, fast training

### 2. Random Forest
- **Type**: Ensemble Learning
- **Use Case**: Robust predictions with feature importance
- **Advantages**: Handles non-linear relationships, resistant to overfitting

### 3. LSTM (Deep Learning)
- **Type**: Recurrent Neural Network
- **Use Case**: Complex pattern recognition
- **Architecture**: 
  - 2 LSTM layers (64 & 32 units)
  - Dropout regularization
  - Dense output layer
- **Advantages**: Captures complex temporal patterns

### 4. XGBoost
- **Type**: Gradient Boosting
- **Use Case**: High-performance predictions
- **Advantages**: State-of-the-art accuracy, feature importance

## 📊 Dataset

The dataset contains WHO air quality measurements with the following parameters:

| Parameter | Description |
|-----------|-------------|
| **WHO Region** | Geographic region |
| **ISO3** | Country code |
| **WHO Country Name** | Country name |
| **City or Locality** | Measurement location |
| **Measurement Year** | Year of measurement |
| **PM2.5 (μg/m³)** | Fine particulate matter concentration (Target) |
| **PM10 (μg/m³)** | Coarse particulate matter |
| **NO2 (μg/m³)** | Nitrogen dioxide levels |
| **Temporal Coverage (%)** | Data completeness metrics |

**Dataset Statistics**:
- Total Records: 32,191
- Valid PM2.5 Samples: ~15,000
- Countries: 118
- Time Period: 2000-2021

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/air-quality-prediction.git
cd air-quality-prediction
```

### Step 2: Install Dependencies

**Option 1: Using requirements.txt (Recommended)**
```bash
pip install -r requirements.txt
```

**Option 2: Manual Installation**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow keras
```

**For Mac M1/M2/M3 (Apple Silicon):**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
pip install tensorflow-macos tensorflow-metal
```

### Step 3: Verify Installation

```bash
python -c "import pandas, numpy, sklearn, xgboost, tensorflow, keras; print('✅ All packages installed!')"
```

## 💻 Usage

### Basic Usage

1. Place your dataset as `air_quality_data.csv` in the project directory
2. Run the main script:

```bash
python air_quality_prediction.py
```

### Custom Dataset Path

Edit the `FILE_PATH` variable in the script:

```python
FILE_PATH = 'path/to/your/dataset.csv'
```

### Expected Output

The script will:
1. ✅ Load and preprocess data
2. ✅ Train all 4 models
3. ✅ Display performance metrics in console
4. ✅ Generate 3 visualization files:
   - `lstm_training_history.png`
   - `model_comparison_scatter.png`
   - `model_metrics_comparison.png`

## 📈 Results

### Sample Performance Metrics

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| Linear Regression | 0.7156 | 8.67 | 6.28 |
| Random Forest | 0.8234 | 6.89 | 4.56 |
| LSTM | 0.8123 | 7.12 | 5.34 |
| **XGBoost** | **0.8456** | **6.45** | **4.23** |

*Note: Actual results may vary based on your dataset*

### Visualizations

#### 1. LSTM Training History
Shows model learning progress over epochs with training and validation metrics.

#### 2. Model Comparison Scatter Plots
Actual vs Predicted PM2.5 values for all four models.

#### 3. Performance Metrics Bar Charts
Side-by-side comparison of R², RMSE, and MAE across all models.

## 📁 Project Structure

```
air-quality-prediction/
│
├── air_quality_prediction.py      # Main script with all models
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── air_quality_data.csv           # Input dataset (not included)
│
└── outputs/                       # Generated visualizations
    ├── lstm_training_history.png
    ├── model_comparison_scatter.png
    └── model_metrics_comparison.png
```

## 🛠️ Technologies Used

### Core Libraries

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting framework
- **TensorFlow/Keras**: Deep learning framework

### Visualization

- **matplotlib**: Plotting library
- **seaborn**: Statistical data visualization

### Models

- **Linear Regression**: Baseline statistical model
- **Random Forest**: Ensemble decision trees
- **LSTM**: Long Short-Term Memory neural network
- **XGBoost**: Extreme Gradient Boosting

## 🔬 Methodology

### Data Preprocessing
1. **Encoding Detection**: Automatic handling of different file encodings
2. **Missing Value Imputation**: Median for numerical, mode for categorical
3. **Feature Engineering**: Created PM_ratio and Data_Quality features
4. **Label Encoding**: Categorical variables converted to numerical
5. **Standardization**: Features scaled using StandardScaler

### Model Training
1. **Train-Test Split**: 80-20 split with random state for reproducibility
2. **Cross-Validation**: Used in LSTM with early stopping
3. **Hyperparameter Tuning**: Optimized for each model type
4. **Evaluation**: Multiple metrics (R², RMSE, MAE)

## 📊 Key Findings

### Feature Importance (Top 5)
1. PM10 concentration
2. NO2 levels
3. Measurement Year
4. PM_ratio (PM2.5/PM10)
5. Data_Quality score

### Model Insights
- **XGBoost** typically provides best overall performance
- **Random Forest** offers excellent balance of accuracy and interpretability
- **LSTM** excels at capturing complex patterns
- **Linear Regression** serves as reliable baseline


### Areas for Contribution
- Additional models (SVM, Neural Networks, etc.)
- Hyperparameter optimization
- Time series analysis
- Real-time prediction API
- Web interface
- Additional datasets

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


## 🙏 Acknowledgments

- World Health Organization (WHO) for air quality data
- scikit-learn community for machine learning tools
- TensorFlow team for deep learning framework
- Open source community for various libraries


---

⭐ **If you find this project useful, please consider giving it a star!** ⭐

Made with ❤️ and Python 🐍
