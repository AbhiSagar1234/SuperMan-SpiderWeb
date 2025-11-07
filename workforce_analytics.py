"""
Workforce Analytics: Training Investment Analysis
Research on demographic and experiential characteristics shaping training investment
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*80)
print("WORKFORCE ANALYTICS: TRAINING INVESTMENT ANALYSIS")
print("="*80)
print()

# ============================================================================
# STEP 1: Load datasets and select required features
# ============================================================================
print("STEP 1: Loading datasets and selecting required features")
print("-"*80)

# Define required features
required_features = ['enrollee_id', 'city_development_index', 'gender',
                    'education_level', 'experience', 'training_hours']

# Load datasets
train_df = pd.read_csv('aug_train.csv')
test_df = pd.read_csv('aug_test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

# Select required features from train (includes target)
train_subset = train_df[required_features].copy()
# Select required features from test (no target)
test_subset = test_df[[f for f in required_features if f != 'training_hours']].copy()

print(f"Training data shape: {train_subset.shape}")
print(f"Test data shape: {test_subset.shape}")
print(f"Training data columns: {train_subset.columns.tolist()}")
print(f"Test data columns: {test_subset.columns.tolist()}")
print()

# ============================================================================
# STEP 2: Handle duplicates - keep first occurrence
# ============================================================================
print("STEP 2: Handling duplicate enrollee_ids")
print("-"*80)

print(f"Duplicates in train before removal: {train_subset.duplicated(subset='enrollee_id').sum()}")
print(f"Duplicates in test before removal: {test_subset.duplicated(subset='enrollee_id').sum()}")

train_subset = train_subset.drop_duplicates(subset='enrollee_id', keep='first')
test_subset = test_subset.drop_duplicates(subset='enrollee_id', keep='first')

print(f"Training data shape after deduplication: {train_subset.shape}")
print(f"Test data shape after deduplication: {test_subset.shape}")
print()

# ============================================================================
# STEP 3: Preprocess numeric features (city_development_index, training_hours)
# ============================================================================
print("STEP 3: Preprocessing numeric features with median imputation")
print("-"*80)

# Calculate medians from training data
cdi_median = train_subset['city_development_index'].median()
training_hours_median = train_subset['training_hours'].median()

print(f"city_development_index median (from train): {cdi_median}")
print(f"training_hours median (from train): {training_hours_median}")

# Convert to float and impute
train_subset['city_development_index'] = pd.to_numeric(
    train_subset['city_development_index'], errors='coerce'
).fillna(cdi_median)

test_subset['city_development_index'] = pd.to_numeric(
    test_subset['city_development_index'], errors='coerce'
).fillna(cdi_median)

train_subset['training_hours'] = pd.to_numeric(
    train_subset['training_hours'], errors='coerce'
).fillna(training_hours_median)

print("Numeric features preprocessed successfully")
print()

# ============================================================================
# STEP 4: Create experience_numeric and experience_category
# ============================================================================
print("STEP 4: Creating experience_numeric and experience_category variables")
print("-"*80)

def map_experience_numeric(val):
    """Map experience to numeric values"""
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    if val_str == '<1':
        return 0.5
    elif val_str == '>20':
        return 21
    else:
        try:
            return float(val_str)
        except:
            return np.nan

# Create experience_numeric for both train and test
train_subset['experience_numeric'] = train_subset['experience'].apply(map_experience_numeric)
test_subset['experience_numeric'] = test_subset['experience'].apply(map_experience_numeric)

# Calculate median from training data
experience_numeric_median = train_subset['experience_numeric'].median()
print(f"experience_numeric median (from train): {experience_numeric_median}")

# Impute missing values
train_subset['experience_numeric'] = train_subset['experience_numeric'].fillna(experience_numeric_median)
test_subset['experience_numeric'] = test_subset['experience_numeric'].fillna(experience_numeric_median)

# Create experience_category (keep original experience as categorical)
train_subset['experience_category'] = train_subset['experience'].astype(str)
test_subset['experience_category'] = test_subset['experience'].astype(str)

print(f"experience_numeric unique values in train: {sorted(train_subset['experience_numeric'].unique())[:10]}...")
print(f"experience_category unique values in train: {sorted(train_subset['experience_category'].unique())}")
print()

# ============================================================================
# STEP 5: Preprocess categorical features (gender, education_level)
# ============================================================================
print("STEP 5: Preprocessing categorical features with mode imputation and one-hot encoding")
print("-"*80)

# Calculate modes from training data
gender_mode = train_subset['gender'].mode()[0]
education_level_mode = train_subset['education_level'].mode()[0]

print(f"gender mode (from train): {gender_mode}")
print(f"education_level mode (from train): {education_level_mode}")

# Impute missing values
train_subset['gender'] = train_subset['gender'].fillna(gender_mode)
test_subset['gender'] = test_subset['gender'].fillna(gender_mode)

train_subset['education_level'] = train_subset['education_level'].fillna(education_level_mode)
test_subset['education_level'] = test_subset['education_level'].fillna(education_level_mode)

# One-hot encode gender (drop=None to keep all columns)
gender_train_encoded = pd.get_dummies(train_subset['gender'], prefix='gender', drop_first=False, dtype=float)
gender_test_encoded = pd.get_dummies(test_subset['gender'], prefix='gender', drop_first=False, dtype=float)

# One-hot encode education_level (drop=None)
education_train_encoded = pd.get_dummies(train_subset['education_level'], prefix='education_level', drop_first=False, dtype=float)
education_test_encoded = pd.get_dummies(test_subset['education_level'], prefix='education_level', drop_first=False, dtype=float)

# One-hot encode experience_category
experience_train_encoded = pd.get_dummies(train_subset['experience_category'], prefix='experience_category', drop_first=False, dtype=float)
experience_test_encoded = pd.get_dummies(test_subset['experience_category'], prefix='experience_category', drop_first=False, dtype=float)

print(f"Gender encoded columns: {gender_train_encoded.columns.tolist()}")
print(f"Education_level encoded columns (first 5): {education_train_encoded.columns.tolist()[:5]}")
print(f"Experience_category encoded columns (first 5): {experience_train_encoded.columns.tolist()[:5]}")
print()

# ============================================================================
# STEP 6: Align encoded columns across train and test
# ============================================================================
print("STEP 6: Aligning encoded columns across train and test")
print("-"*80)

def align_columns(train_encoded, test_encoded):
    """Ensure train and test have same columns"""
    # Get all unique columns
    all_columns = sorted(set(train_encoded.columns) | set(test_encoded.columns))

    # Add missing columns with zeros
    for col in all_columns:
        if col not in train_encoded.columns:
            train_encoded[col] = 0.0
        if col not in test_encoded.columns:
            test_encoded[col] = 0.0

    # Reorder columns
    train_encoded = train_encoded[all_columns]
    test_encoded = test_encoded[all_columns]

    return train_encoded, test_encoded

gender_train_encoded, gender_test_encoded = align_columns(gender_train_encoded, gender_test_encoded)
education_train_encoded, education_test_encoded = align_columns(education_train_encoded, education_test_encoded)
experience_train_encoded, experience_test_encoded = align_columns(experience_train_encoded, experience_test_encoded)

print(f"Aligned gender columns: {len(gender_train_encoded.columns)}")
print(f"Aligned education_level columns: {len(education_train_encoded.columns)}")
print(f"Aligned experience_category columns: {len(experience_train_encoded.columns)}")
print()

# ============================================================================
# STEP 7: Construct preprocessed datasets
# ============================================================================
print("STEP 7: Constructing preprocessed datasets")
print("-"*80)

# Create train dataset with all features
train_processed = pd.DataFrame({
    'enrollee_id': train_subset['enrollee_id'].values,
    'city_development_index': train_subset['city_development_index'].values,
    'experience_numeric': train_subset['experience_numeric'].values,
    'training_hours': train_subset['training_hours'].values
})

# Add encoded features
train_processed = pd.concat([
    train_processed,
    gender_train_encoded.reset_index(drop=True),
    education_train_encoded.reset_index(drop=True),
    experience_train_encoded.reset_index(drop=True)
], axis=1)

# Create test dataset (no training_hours)
test_processed = pd.DataFrame({
    'enrollee_id': test_subset['enrollee_id'].values,
    'city_development_index': test_subset['city_development_index'].values,
    'experience_numeric': test_subset['experience_numeric'].values
})

# Add encoded features
test_processed = pd.concat([
    test_processed,
    gender_test_encoded.reset_index(drop=True),
    education_test_encoded.reset_index(drop=True),
    experience_test_encoded.reset_index(drop=True)
], axis=1)

print(f"Processed train shape: {train_processed.shape}")
print(f"Processed test shape: {test_processed.shape}")
print()

# ============================================================================
# STEP 8: VIF Testing on numeric predictors
# ============================================================================
print("STEP 8: Performing VIF testing on numeric predictors")
print("-"*80)

# Numeric predictors for VIF testing
numeric_predictors = ['city_development_index', 'experience_numeric']
X_vif = train_processed[numeric_predictors].copy()

# Add constant for VIF calculation
from statsmodels.tools.tools import add_constant
X_vif_const = add_constant(X_vif)

# Calculate initial VIF
vif_data = pd.DataFrame()
vif_data["Feature"] = X_vif_const.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif_const.values, i)
                   for i in range(X_vif_const.shape[1])]

print("Initial VIF values:")
print(vif_data)
print()

# Iteratively remove variables with VIF > 10
remaining_features = numeric_predictors.copy()
iteration = 1

while True:
    X_vif = train_processed[remaining_features].copy()
    X_vif_const = add_constant(X_vif)

    vif_values = [variance_inflation_factor(X_vif_const.values, i)
                  for i in range(X_vif_const.shape[1])]

    # Skip constant in VIF check
    max_vif = max(vif_values[1:])  # Skip constant at index 0
    max_vif_idx = vif_values.index(max_vif)

    if max_vif > 10:
        removed_feature = X_vif_const.columns[max_vif_idx]
        print(f"Iteration {iteration}: Removing '{removed_feature}' with VIF = {max_vif:.4f}")
        remaining_features.remove(removed_feature)
        iteration += 1
    else:
        break

print()
print(f"Final VIF-filtered numeric features: {remaining_features}")
print()

# Final VIF values
X_vif_final = train_processed[remaining_features].copy()
X_vif_final_const = add_constant(X_vif_final)
vif_data_final = pd.DataFrame()
vif_data_final["Feature"] = X_vif_final_const.columns
vif_data_final["VIF"] = [variance_inflation_factor(X_vif_final_const.values, i)
                         for i in range(X_vif_final_const.shape[1])]
print("Final VIF values:")
print(vif_data_final)
print()

# ============================================================================
# STEP 9: Standardize numeric predictors using z-score
# ============================================================================
print("STEP 9: Standardizing numeric predictors using z-score normalization")
print("-"*80)

scaler = StandardScaler()

# Fit on train, transform both
train_processed[remaining_features] = scaler.fit_transform(train_processed[remaining_features])
test_processed[remaining_features] = scaler.transform(test_processed[remaining_features])

print(f"Standardized features: {remaining_features}")
print(f"Train mean: {train_processed[remaining_features].mean().values}")
print(f"Train std: {train_processed[remaining_features].std().values}")
print()

# ============================================================================
# STEP 10: PCA Analysis (Diagnostic Only)
# ============================================================================
print("STEP 10: Conducting PCA analysis on standardized predictors")
print("-"*80)

# Perform PCA on standardized numeric predictors from train
X_pca = train_processed[remaining_features].copy()

pca_full = PCA()
pca_full.fit(X_pca)

explained_variance_ratio = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

# Find minimum components for >= 85% variance
n_components_85 = np.argmax(cumulative_variance >= 0.85) + 1

print(f"Explained variance ratio: {explained_variance_ratio}")
print(f"Cumulative variance: {cumulative_variance}")
print(f"Number of components for >=85% variance: {n_components_85}")
print()

# Calculate maximum absolute loading value: eigenvectors × √eigenvalue
# Loadings = eigenvectors × sqrt(eigenvalues)
eigenvalues = pca_full.explained_variance_
eigenvectors = pca_full.components_

loadings = eigenvectors.T * np.sqrt(eigenvalues)
max_absolute_loading = np.max(np.abs(loadings))

print(f"Maximum absolute loading value: {max_absolute_loading}")
print()

# ============================================================================
# STEP 11: Combine train and test datasets vertically
# ============================================================================
print("STEP 11: Combining train and test datasets vertically")
print("-"*80)

# Get shared feature columns (excluding training_hours and enrollee_id)
shared_features = [col for col in train_processed.columns
                   if col in test_processed.columns and col not in ['enrollee_id', 'training_hours']]

print(f"Shared features: {len(shared_features)} columns")
print(f"First 10 shared features: {shared_features[:10]}")
print()

# Create combined dataset
train_combined = train_processed[shared_features + ['training_hours']].copy()
train_combined['is_train'] = 1

test_combined = test_processed[shared_features].copy()
test_combined['training_hours'] = np.nan  # Add NaN for test set
test_combined['is_train'] = 0

combined_data = pd.concat([train_combined, test_combined], axis=0, ignore_index=True)

print(f"Combined dataset shape: {combined_data.shape}")
print(f"Train samples in combined: {combined_data['is_train'].sum()}")
print(f"Test samples in combined: {(combined_data['is_train'] == 0).sum()}")
print()

# ============================================================================
# STEP 12: Build RandomForestRegressor and train-validation split
# ============================================================================
print("STEP 12: Building RandomForestRegressor and performing train-validation split")
print("-"*80)

# Extract labeled data (original training set)
labeled_data = combined_data[combined_data['is_train'] == 1].copy()
labeled_data = labeled_data.drop('is_train', axis=1)

# Separate features and target
X = labeled_data.drop('training_hours', axis=1)
y = labeled_data['training_hours']

# 80:20 train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, shuffle=True, random_state=42
)

print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print()

# Train RandomForestRegressor
print("Training RandomForestRegressor...")
rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Predict on validation set
y_val_pred = rf_model.predict(X_val)

# Calculate metrics
val_r2 = r2_score(y_val, y_val_pred)
val_mae = mean_absolute_error(y_val, y_val_pred)

print(f"Validation R² score: {val_r2:.6f}")
print(f"Validation Mean Absolute Error: {val_mae:.6f}")
print()

# ============================================================================
# STEP 13: Report top 3 feature importances
# ============================================================================
print("STEP 13: Reporting top 3 feature importance scores")
print("-"*80)

feature_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top 3 feature importances:")
for idx, row in feature_importances.head(3).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print()

# ============================================================================
# STEP 14: Create Pearson correlation heatmap
# ============================================================================
print("STEP 14: Creating Pearson correlation heatmap")
print("-"*80)

# Select numeric predictors including training_hours
numeric_cols = remaining_features + ['training_hours']
corr_data = train_processed[numeric_cols].copy()

# Calculate Pearson correlation
correlation_matrix = corr_data.corr(method='pearson')

# Find maximum absolute off-diagonal correlation
# Set diagonal to NaN to exclude it
corr_matrix_no_diag = correlation_matrix.copy()
np.fill_diagonal(corr_matrix_no_diag.values, np.nan)
max_abs_offdiag_corr = np.nanmax(np.abs(corr_matrix_no_diag.values))

print(f"Maximum absolute off-diagonal correlation: {max_abs_offdiag_corr:.6f}")
print()

# Create heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm',
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Features', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("Correlation heatmap saved as 'correlation_matrix.png'")
print()

# ============================================================================
# STEP 15: Compute residual diagnostics
# ============================================================================
print("STEP 15: Computing residual diagnostics (skewness, kurtosis)")
print("-"*80)

# Calculate residuals
residuals = y_val - y_val_pred

# Compute skewness and kurtosis
residual_skewness = skew(residuals, bias=False)
residual_kurtosis = kurtosis(residuals, fisher=False, bias=False)

# Binary indicator: 1 if |skewness| < 0.5 and |kurtosis - 3| < 1, else 0
binary_indicator = 1 if (abs(residual_skewness) < 0.5 and abs(residual_kurtosis - 3) < 1) else 0

print(f"Residual skewness: {residual_skewness:.6f}")
print(f"Residual kurtosis (Pearson, fisher=False): {residual_kurtosis:.6f}")
print(f"Binary indicator: {binary_indicator}")
print()

# ============================================================================
# SUMMARY OF ALL NUMERIC OUTPUTS
# ============================================================================
print("="*80)
print("SUMMARY OF NUMERIC OUTPUTS")
print("="*80)
print()

print("PCA Analysis:")
print(f"  - Number of components for >=85% cumulative variance: {n_components_85}")
print(f"  - Maximum absolute loading value: {max_absolute_loading:.6f}")
print()

print("Model Performance:")
print(f"  - Validation R² score: {val_r2:.6f}")
print(f"  - Mean Absolute Error: {val_mae:.6f}")
print()

print("Top 3 Feature Importances:")
for idx, row in feature_importances.head(3).iterrows():
    print(f"  - {row['Feature']}: {row['Importance']:.4f}")
print()

print("Correlation Analysis:")
print(f"  - Maximum absolute off-diagonal correlation: {max_abs_offdiag_corr:.6f}")
print()

print("Residual Diagnostics:")
print(f"  - Skewness: {residual_skewness:.6f}")
print(f"  - Kurtosis: {residual_kurtosis:.6f}")
print(f"  - Binary indicator: {binary_indicator}")
print()

print("="*80)
print("ANALYSIS COMPLETE")
print("="*80)
