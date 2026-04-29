"""
Data Preprocessing Module

Handles missing value imputation, encoding, and scaling of features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from typing import Dict, Tuple, Optional, List
import logging
import joblib

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Class for preprocessing the student dropout dataset.
    
    Handles missing values, encoding, and scaling operations.
    """
    
    def __init__(self):
        """Initialize the DataPreprocessor with encoders and scalers."""
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.numerical_imputer = SimpleImputer(strategy='median')
        self.categorical_imputer = SimpleImputer(strategy='most_frequent')
        self.fitted = False
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numerical features: Median imputation
        - Categorical features: Mode imputation
        - Family_Income: Group-based median imputation
        
        Args:
            df (pd.DataFrame): Input dataframe with missing values
            
        Returns:
            pd.DataFrame: Dataframe with imputed values
        """
        df_clean = df.copy()
        logger.info(f"Handling missing values. Initial missing count: {df.isnull().sum().sum()}")
        
        # Numerical features imputation with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols_with_missing = [col for col in numerical_cols 
                                        if df[col].isnull().any()]
        
        if numerical_cols_with_missing:
            logger.info(f"Imputing numerical columns: {numerical_cols_with_missing}")
            df_clean[numerical_cols_with_missing] = self.numerical_imputer.fit_transform(
                df_clean[numerical_cols_with_missing]
            )
        
        # Family_Income - group-based imputation
        if 'Family_Income' in df_clean.columns:
            if df_clean['Family_Income'].isnull().any():
                logger.info("Imputing Family_Income using group medians")
                df_clean['Family_Income'] = df_clean.groupby(
                    ['Department', 'Semester']
                )['Family_Income'].transform(lambda x: x.fillna(x.median()))
                # Fallback to overall median if groups are all null
                df_clean['Family_Income'] = df_clean['Family_Income'].fillna(
                    df_clean['Family_Income'].median()
                )
        
        # Categorical features imputation
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols_with_missing = [col for col in categorical_cols 
                                          if df[col].isnull().any()]
        
        if categorical_cols_with_missing:
            logger.info(f"Imputing categorical columns: {categorical_cols_with_missing}")
            df_clean[categorical_cols_with_missing] = self.categorical_imputer.fit_transform(
                df_clean[categorical_cols_with_missing]
            )
        
        remaining_missing = df_clean.isnull().sum().sum()
        logger.info(f"Remaining missing values after imputation: {remaining_missing}")
        
        return df_clean
    
    def encode_categorical(self, df: pd.DataFrame, 
                          categorical_cols: List[str]) -> pd.DataFrame:
        """
        Encode categorical variables using Label Encoding.
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (List[str]): List of categorical columns to encode
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical variables
        """
        df_encoded = df.copy()
        logger.info(f"Encoding {len(categorical_cols)} categorical columns")
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[f'{col}_Encoded'] = le.fit_transform(
                    df_encoded[col].astype(str)
                )
                self.label_encoders[col] = le
                logger.debug(f"Encoded '{col}': {len(le.classes_)} unique values")
        
        return df_encoded
    
    def one_hot_encode(self, df: pd.DataFrame, 
                      columns: List[str]) -> pd.DataFrame:
        """
        One-hot encode specified columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (List[str]): Columns to one-hot encode
            
        Returns:
            pd.DataFrame: Dataframe with one-hot encoded columns
        """
        df_encoded = df.copy()
        
        for col in columns:
            if col in df_encoded.columns:
                dummies = pd.get_dummies(df_encoded[col], prefix=col[:4])
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                logger.debug(f"One-hot encoded '{col}': created {len(dummies.columns)} columns")
        
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, 
                      numerical_cols: List[str]) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            df (pd.DataFrame): Input dataframe
            numerical_cols (List[str]): Numerical columns to scale
            
        Returns:
            pd.DataFrame: Dataframe with scaled numerical features
        """
        df_scaled = df.copy()
        logger.info(f"Scaling {len(numerical_cols)} numerical features")
        
        # Filter columns that exist in dataframe
        cols_to_scale = [col for col in numerical_cols if col in df_scaled.columns]
        
        if cols_to_scale:
            scaled_values = self.scaler.fit_transform(df_scaled[cols_to_scale])
            scaled_cols = [f'{col}_Scaled' for col in cols_to_scale]
            df_scaled[scaled_cols] = scaled_values
            logger.debug(f"Created {len(scaled_cols)} scaled features")
        
        self.fitted = True
        return df_scaled
    
    def preprocess(self, df: pd.DataFrame, 
                  categorical_cols: List[str],
                  numerical_cols: List[str],
                  one_hot_cols: List[str] = None) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.
        
        Args:
            df (pd.DataFrame): Raw input dataframe
            categorical_cols (List[str]): Categorical columns to encode
            numerical_cols (List[str]): Numerical columns to scale
            one_hot_cols (List[str], optional): Columns to one-hot encode
            
        Returns:
            pd.DataFrame: Fully preprocessed dataframe
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 2: Encode categorical variables
        df = self.encode_categorical(df, categorical_cols)
        
        # Step 3: One-hot encode if specified
        if one_hot_cols:
            df = self.one_hot_encode(df, one_hot_cols)
        
        # Step 4: Scale numerical features
        df = self.scale_features(df, numerical_cols)
        
        logger.info("Preprocessing pipeline completed successfully")
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df (pd.DataFrame): New data to transform
            
        Returns:
            pd.DataFrame: Transformed dataframe
        """
        if not self.fitted:
            raise ValueError("Preprocessor not fitted. Call preprocess() first.")
        
        df_transformed = self.handle_missing_values(df)
        
        # Apply fitted encoders
        for col, le in self.label_encoders.items():
            if col in df_transformed.columns:
                df_transformed[f'{col}_Encoded'] = le.transform(
                    df_transformed[col].astype(str)
                )
        
        # Apply fitted scaler
        numerical_cols = [col for col in df_transformed.columns 
                         if col in self.scaler.feature_names_in_]
        if numerical_cols:
            scaled_values = self.scaler.transform(df_transformed[numerical_cols])
            df_transformed[[f'{col}_Scaled' for col in numerical_cols]] = scaled_values
        
        return df_transformed
    
    def save_preprocessor(self, filepath: str):
        """
        Save the preprocessor objects for later use.
        
        Args:
            filepath (str): Path to save the preprocessor
        """
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'numerical_imputer': self.numerical_imputer,
            'categorical_imputer': self.categorical_imputer,
            'fitted': self.fitted
        }
        joblib.dump(preprocessor_data, filepath)
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """
        Load saved preprocessor objects.
        
        Args:
            filepath (str): Path to the saved preprocessor
        """
        preprocessor_data = joblib.load(filepath)
        self.label_encoders = preprocessor_data['label_encoders']
        self.scaler = preprocessor_data['scaler']
        self.numerical_imputer = preprocessor_data['numerical_imputer']
        self.categorical_imputer = preprocessor_data['categorical_imputer']
        self.fitted = preprocessor_data['fitted']
        logger.info(f"Preprocessor loaded from {filepath}")