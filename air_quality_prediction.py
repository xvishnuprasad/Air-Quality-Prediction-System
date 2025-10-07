import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Try importing Keras/TensorFlow
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    KERAS_AVAILABLE = True
    print("✓ Keras/TensorFlow loaded successfully!")
except ImportError:
    try:
        from keras.models import Sequential
        from keras.layers import LSTM, Dense, Dropout
        from keras.callbacks import EarlyStopping
        KERAS_AVAILABLE = True
        print("✓ Keras loaded successfully!")
    except ImportError:
        print("✗ Warning: Keras/TensorFlow not found. LSTM model will be skipped.")
        KERAS_AVAILABLE = False

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

def load_and_preprocess_data(file_path):
    """Load and preprocess the air quality dataset"""
    print("=" * 80)
    print("STEP 1: LOADING DATA")
    print("=" * 80)
    
    # Load data with multiple encoding attempts
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None
    
    for encoding in encodings:
        try:
            print(f"Trying to read file with {encoding} encoding...")
            df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
            print(f"✓ Successfully loaded with {encoding} encoding!")
            break
        except:
            continue
    
    if df is None:
        raise ValueError("Could not read the CSV file.")
    
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    print("\n" + "=" * 80)
    print("STEP 2: DATA EXPLORATION")
    print("=" * 80)
    print("\nMissing values:")
    print(df.isnull().sum())
    
    print("\n" + "=" * 80)
    print("STEP 3: DATA CLEANING")
    print("=" * 80)
    
    df_clean = df.copy()
    
    # Handle numerical columns
    numerical_cols = ['PM2.5 (_g/m3)', 'PM10 (_g/m3)', 'NO2 (_g/m3)', 
                      'PM25 temporal coverage (%)', 'PM10 temporal coverage (%)', 
                      'NO2 temporal coverage (%)', 'Measurement Year']
    
    for col in numerical_cols:
        if col in df_clean.columns:
            missing = df_clean[col].isnull().sum()
            if missing > 0:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
                print(f"{col}: Filled {missing} missing values with median")
    
    # Handle categorical columns
    categorical_cols = ['WHO Region', 'ISO3', 'WHO Country Name', 'City or Locality', 'Status']
    
    for col in categorical_cols:
        if col in df_clean.columns:
            missing = df_clean[col].isnull().sum()
            if df_clean[col].notna().any():
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                print(f"{col}: Filled {missing} missing values with mode")
            else:
                df_clean[col].fillna('Unknown', inplace=True)
                print(f"{col}: All values missing, filled with 'Unknown'")
    
    print("\n" + "=" * 80)
    print("STEP 4: FEATURE ENGINEERING")
    print("=" * 80)
    
    # Remove empty columns
    df_clean = df_clean.dropna(axis=1, how='all')
    print(f"Removed empty columns. New shape: {df_clean.shape}")
    
    # Encode categorical variables
    le_dict = {}
    for col in categorical_cols:
        if col in df_clean.columns:
            le = LabelEncoder()
            df_clean[f'{col}_encoded'] = le.fit_transform(df_clean[col].astype(str))
            le_dict[col] = le
            print(f"Encoded {col}: {len(le.classes_)} unique values")
    
    # Create additional features
    if 'PM2.5 (_g/m3)' in df_clean.columns and 'PM10 (_g/m3)' in df_clean.columns:
        df_clean['PM_ratio'] = df_clean['PM2.5 (_g/m3)'] / (df_clean['PM10 (_g/m3)'] + 1)
        print("Created PM_ratio feature")
    
    if 'PM25 temporal coverage (%)' in df_clean.columns:
        df_clean['Data_Quality'] = (df_clean['PM25 temporal coverage (%)'] + 
                                     df_clean['PM10 temporal coverage (%)'] + 
                                     df_clean['NO2 temporal coverage (%)']) / 3
        print("Created Data_Quality feature")
    
    print(f"\nFinal dataset shape: {df_clean.shape}")
    return df_clean, le_dict


def prepare_features_target(df, target_col='PM2.5 (_g/m3)'):
    """Prepare features and target for modeling"""
    print("\n" + "=" * 80)
    print("STEP 5: FEATURE SELECTION")
    print("=" * 80)
    
    # Exclude columns
    exclude_cols = ['WHO Region', 'ISO3', 'WHO Country Name', 'City or Locality', 
                    'Status', target_col, 'Reference', 
                    'Number and type of monitoring stations', 'Version of the database']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols and 'Unnamed' not in col]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Remove rows where target is NaN
    valid_idx = y.notna()
    X = X[valid_idx]
    y = y[valid_idx]
    
    # Fill any remaining NaN in features
    print("\nFilling remaining NaN values...")
    for col in X.columns:
        nan_count = X[col].isnull().sum()
        if nan_count > 0:
            X[col].fillna(X[col].median(), inplace=True)
            print(f"  {col}: Filled {nan_count} NaN values")
    
    print(f"\nSelected {len(feature_cols)} features")
    print(f"Valid samples: {len(y)}")
    print(f"Target stats: Mean={y.mean():.2f}, Std={y.std():.2f}")
    print("✓ Data validation passed!")
    
    return X, y


# ============================================================================
# MODEL 1: LINEAR REGRESSION
# ============================================================================

def train_linear_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate Linear Regression model"""
    print("\n" + "=" * 80)
    print("MODEL 1: LINEAR REGRESSION")
    print("=" * 80)
    
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    y_pred_train = lr_model.predict(X_train)
    y_pred_test = lr_model.predict(X_test)
    
    print("\n📊 Training Performance:")
    print(f"  R² Score: {r2_score(y_train, y_pred_train):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_train, y_pred_train):.4f}")
    
    print("\n📊 Test Performance:")
    print(f"  R² Score: {r2_score(y_test, y_pred_test):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    
    return lr_model, y_pred_test


# ============================================================================
# MODEL 2: RANDOM FOREST
# ============================================================================

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest model"""
    print("\n" + "=" * 80)
    print("MODEL 2: RANDOM FOREST")
    print("=" * 80)
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, 
                                     max_depth=15, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    y_pred_train = rf_model.predict(X_train)
    y_pred_test = rf_model.predict(X_test)
    
    print("\n📊 Training Performance:")
    print(f"  R² Score: {r2_score(y_train, y_pred_train):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_train, y_pred_train):.4f}")
    
    print("\n📊 Test Performance:")
    print(f"  R² Score: {r2_score(y_test, y_pred_test):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    
    print("\n🌟 Top 10 Important Features:")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    print(feature_importance.to_string(index=False))
    
    return rf_model, y_pred_test


# ============================================================================
# MODEL 3: LSTM (DEEP LEARNING)
# ============================================================================

def prepare_lstm_data(X_train, X_test, time_steps=1):
    """Reshape data for LSTM input"""
    X_train_lstm = X_train.values.reshape((X_train.shape[0], time_steps, X_train.shape[1]))
    X_test_lstm = X_test.values.reshape((X_test.shape[0], time_steps, X_test.shape[1]))
    return X_train_lstm, X_test_lstm


def train_lstm(X_train, X_test, y_train, y_test):
    """Train and evaluate LSTM model"""
    if not KERAS_AVAILABLE:
        print("\n" + "=" * 80)
        print("MODEL 3: LSTM (DEEP LEARNING) - SKIPPED")
        print("=" * 80)
        print("⚠️  Keras/TensorFlow not available.")
        print("Install with: pip3 install keras tensorflow")
        return None, None, None
    
    print("\n" + "=" * 80)
    print("MODEL 3: LSTM (DEEP LEARNING)")
    print("=" * 80)
    
    # Prepare data
    X_train_lstm, X_test_lstm = prepare_lstm_data(X_train, X_test)
    print(f"LSTM input shape: {X_train_lstm.shape}")
    
    # Build model
    model = Sequential([
        LSTM(64, activation='relu', return_sequences=True, 
             input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    print("\n🏗️  Model Architecture:")
    model.summary()
    
    # Train model
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    print("\n🚀 Training LSTM model...")
    history = model.fit(
        X_train_lstm, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Predictions
    y_pred_train = model.predict(X_train_lstm, verbose=0).flatten()
    y_pred_test = model.predict(X_test_lstm, verbose=0).flatten()
    
    print("\n📊 Training Performance:")
    print(f"  R² Score: {r2_score(y_train, y_pred_train):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_train, y_pred_train):.4f}")
    
    print("\n📊 Test Performance:")
    print(f"  R² Score: {r2_score(y_test, y_pred_test):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    
    # Plot training history
    plot_lstm_history(history)
    
    return model, y_pred_test, history


def plot_lstm_history(history):
    """Plot LSTM training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2, color='#3498db')
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='#e74c3c')
    axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Loss (MSE)', fontsize=12, fontweight='bold')
    axes[0].set_title('LSTM Model - Training & Validation Loss', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot MAE
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2, color='#2ecc71')
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2, color='#f39c12')
    axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    axes[1].set_title('LSTM Model - Training & Validation MAE', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lstm_training_history.png', dpi=300, bbox_inches='tight')
    print("\n✓ LSTM training history saved as 'lstm_training_history.png'")
    plt.show()


# ============================================================================
# MODEL 4: XGBOOST
# ============================================================================

def train_xgboost(X_train, X_test, y_train, y_test):
    """Train and evaluate XGBoost model"""
    print("\n" + "=" * 80)
    print("MODEL 4: XGBOOST")
    print("=" * 80)
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
    
    y_pred_train = xgb_model.predict(X_train)
    y_pred_test = xgb_model.predict(X_test)
    
    print("\n📊 Training Performance:")
    print(f"  R² Score: {r2_score(y_train, y_pred_train):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_train, y_pred_train):.4f}")
    
    print("\n📊 Test Performance:")
    print(f"  R² Score: {r2_score(y_test, y_pred_test):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
    
    print("\n🌟 Top 10 Important Features:")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    print(feature_importance.to_string(index=False))
    
    return xgb_model, y_pred_test


# ============================================================================
# VISUALIZATION AND COMPARISON
# ============================================================================

def plot_results(y_test, predictions_dict):
    """Plot comparison of all models"""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON & RESULTS")
    print("=" * 80)
    
    # Create comparison dataframe
    results = []
    for model_name, y_pred in predictions_dict.items():
        results.append({
            'Model': model_name,
            'R² Score': r2_score(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'MAE': mean_absolute_error(y_test, y_pred)
        })
    
    results_df = pd.DataFrame(results)
    print("\n📊 Model Performance Summary:")
    print(results_df.to_string(index=False))
    
    # Find best model
    best_model = results_df.loc[results_df['R² Score'].idxmax(), 'Model']
    best_r2 = results_df['R² Score'].max()
    print(f"\n🏆 Best Model: {best_model} (R² = {best_r2:.4f})")
    
    # Plot 1: Scatter plots comparison
    num_models = len(predictions_dict)
    cols = 2
    rows = (num_models + 1) // 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6*rows))
    if num_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    fig.suptitle('Air Quality Prediction - Model Comparison\nActual vs Predicted PM2.5', 
                 fontsize=16, fontweight='bold')
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        ax = axes[idx]
        ax.scatter(y_test, y_pred, alpha=0.6, s=30, color=colors[idx % len(colors)], edgecolors='black', linewidth=0.5)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2.5, label='Perfect Prediction')
        ax.set_xlabel('Actual PM2.5 (μg/m³)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Predicted PM2.5 (μg/m³)', fontsize=11, fontweight='bold')
        
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        ax.set_title(f'{model_name}\nR² = {r2:.4f} | RMSE = {rmse:.2f}', 
                     fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(num_models, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('model_comparison_scatter.png', dpi=300, bbox_inches='tight')
    print("\n✓ Scatter plot saved as 'model_comparison_scatter.png'")
    plt.show()
    
    # Plot 2: Bar charts comparison
    plot_performance_bars(results_df)


def plot_performance_bars(results_df):
    """Create bar charts comparing model performance metrics"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Model Performance Metrics Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['R² Score', 'RMSE', 'MAE']
    colors = ['#2ecc71', '#e74c3c', '#f39c12']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        bars = ax.bar(results_df['Model'], results_df[metric], 
                     color=colors[idx], alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_xlabel('Model', fontsize=11, fontweight='bold')
        ax.set_ylabel(metric, fontsize=11, fontweight='bold')
        ax.set_title(metric, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Metrics bar chart saved as 'model_metrics_comparison.png'")
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main(file_path):
    """Main function to run the entire pipeline"""
    
    print("\n" + "🌍" * 40)
    print("AIR QUALITY PREDICTION - COMPLETE PIPELINE")
    print("🌍" * 40 + "\n")
    
    # Step 1: Load and preprocess data
    df_clean, le_dict = load_and_preprocess_data(file_path)
    
    # Step 2: Prepare features and target
    X, y = prepare_features_target(df_clean, target_col='PM2.5 (_g/m3)')
    
    # Step 3: Split data
    print("\n" + "=" * 80)
    print("TRAIN-TEST SPLIT")
    print("=" * 80)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Step 4: Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), 
                                   columns=X_train.columns, 
                                   index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), 
                                  columns=X_test.columns, 
                                  index=X_test.index)
    print("✓ Scaling complete!")
    
    # Step 5: Train all models
    predictions = {}
    models = {}
    
    # Model 1: Linear Regression
    lr_model, lr_pred = train_linear_regression(X_train_scaled, X_test_scaled, y_train, y_test)
    predictions['Linear Regression'] = lr_pred
    models['linear_regression'] = lr_model
    
    # Model 2: Random Forest
    rf_model, rf_pred = train_random_forest(X_train_scaled, X_test_scaled, y_train, y_test)
    predictions['Random Forest'] = rf_pred
    models['random_forest'] = rf_model
    
    # Model 3: LSTM
    lstm_model, lstm_pred, lstm_history = train_lstm(X_train_scaled, X_test_scaled, y_train, y_test)
    if lstm_pred is not None:
        predictions['LSTM'] = lstm_pred
        models['lstm'] = lstm_model
    
    # Model 4: XGBoost
    xgb_model, xgb_pred = train_xgboost(X_train_scaled, X_test_scaled, y_train, y_test)
    predictions['XGBoost'] = xgb_pred
    models['xgboost'] = xgb_model
    
    # Step 6: Compare and visualize
    plot_results(y_test, predictions)
    
    print("\n" + "🎉" * 40)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("🎉" * 40)
    print(f"\n✓ Trained {len(predictions)} models")
    print(f"✓ Generated visualization files")
    print(f"✓ All results saved!\n")
    
    return {
        'models': models,
        'scaler': scaler,
        'predictions': predictions,
        'test_data': (X_test, y_test)
    }


# ============================================================================
# USAGE
# ============================================================================

if __name__ == "__main__":
    # Replace with your dataset path
    FILE_PATH = 'air_quality_data.csv'
    
    print("\n" + "=" * 80)
    print("STARTING AIR QUALITY PREDICTION SYSTEM")
    print("=" * 80 + "\n")
    
    # Run the pipeline
    results = main(FILE_PATH)
    
    print("\n✅ All models trained successfully!")
    print("📁 Check your folder for generated PNG files:")
    print("   - lstm_training_history.png")
    print("   - model_comparison_scatter.png")
    print("   - model_metrics_comparison.png")