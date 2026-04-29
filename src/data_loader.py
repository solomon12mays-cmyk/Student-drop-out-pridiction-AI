"""
Data Loading Module

Handles loading, validation, and initial inspection of the student dropout dataset.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional, Union
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Class for loading and validating the student dropout dataset.
    
    Handles various data formats and provides data quality checks.
    """
    
    def __init__(self, filepath: Union[str, Path]):
        """
        Initialize the DataLoader with the dataset filepath.
        
        Args:
            filepath (str or Path): Path to the CSV dataset file
        """
        self.filepath = Path(filepath)
        self.df = None
        self.metadata = {}
        
    def load_data(self) -> pd.DataFrame:
        """
        Load the dataset from CSV file.
        
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file is empty or corrupted
        """
        if not self.filepath.exists():
            raise FileNotFoundError(f"Dataset file not found at {self.filepath}")
        
        try:
            logger.info(f"Loading data from {self.filepath}")
            self.df = pd.read_csv(self.filepath)
            
            if self.df.empty:
                raise ValueError("Dataset is empty")
            
            logger.info(f"Successfully loaded {len(self.df):,} records with {len(self.df.columns)} columns")
            return self.df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
            
    def get_basic_info(self) -> Dict:
        """
        Get basic information about the dataset.
        
        Returns:
            Dict: Dictionary containing dataset metadata
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        self.metadata = {
            'n_samples': len(self.df),
            'n_features': len(self.df.columns) - 1,  # Excluding target
            'n_categorical': len(self.df.select_dtypes(include=['object']).columns),
            'n_numerical': len(self.df.select_dtypes(include=[np.number]).columns),
            'missing_values': self.df.isnull().sum().sum(),
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        
        logger.info(f"Dataset contains {self.metadata['n_samples']:,} samples and {self.metadata['n_features']} features")
        return self.metadata
    
    def validate_data(self) -> Tuple[bool, list]:
        """
        Validate the dataset for common issues.
        
        Returns:
            Tuple[bool, list]: (is_valid, list of issues found)
        """
        issues = []
        
        if self.df is None:
            issues.append("Data not loaded")
            return False, issues
        
        # Check for required columns
        required_cols = ['GPA', 'Attendance_Rate', 'Dropout', 'Study_Hours_per_Day']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
        
        # Check for duplicate rows
        n_duplicates = self.df.duplicated().sum()
        if n_duplicates > 0:
            issues.append(f"Found {n_duplicates} duplicate rows")
        
        # Check target variable
        if 'Dropout' in self.df.columns:
            unique_values = self.df['Dropout'].unique()
            if not set(unique_values).issubset({0, 1}):
                issues.append(f"Target variable has unexpected values: {unique_values}")
        
        # Check for constant columns
        for col in self.df.columns:
            if self.df[col].nunique() == 1:
                issues.append(f"Column '{col}' has constant value")
        
        # Check data types
        if 'Age' in self.df.columns:
            if not pd.api.types.is_numeric_dtype(self.df['Age']):
                issues.append("Age column should be numeric")
        
        is_valid = len(issues) == 0
        if is_valid:
            logger.info("Data validation passed successfully")
        else:
            logger.warning(f"Found {len(issues)} issues during validation")
            
        return is_valid, issues
    
    def get_feature_categories(self) -> Dict[str, list]:
        """
        Categorize features by type.
        
        Returns:
            Dict[str, list]: Dictionary with feature categories
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Remove ID and target columns
        feature_df = self.df.drop(columns=['Student_ID', 'Dropout'], errors='ignore')
        
        categories = {
            'numerical': feature_df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical': feature_df.select_dtypes(include=['object']).columns.tolist(),
            'binary': [col for col in feature_df.columns if feature_df[col].nunique() == 2]
        }
        
        return categories
    
    def get_data_summary(self) -> pd.DataFrame:
        """
        Generate a comprehensive data summary.
        
        Returns:
            pd.DataFrame: Summary statistics for each column
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        summary = pd.DataFrame({
            'Column': self.df.columns,
            'Type': self.df.dtypes.values,
            'Non_Null_Count': self.df.count().values,
            'Missing_Count': self.df.isnull().sum().values,
            'Missing_Pct': (self.df.isnull().sum() / len(self.df) * 100).values,
            'Unique_Values': self.df.nunique().values
        })
        
        return summary
    
    def load_and_validate(self) -> pd.DataFrame:
        """
        Convenience method to load, validate, and return data.
        
        Returns:
            pd.DataFrame: Loaded and validated dataset
        """
        self.load_data()
        is_valid, issues = self.validate_data()
        
        if not is_valid:
            logger.warning("Data validation issues found. Review before proceeding.")
            for issue in issues:
                logger.warning(f"  - {issue}")
        
        self.get_basic_info()
        return self.df