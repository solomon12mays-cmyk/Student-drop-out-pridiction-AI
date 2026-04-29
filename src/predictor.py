"""
Dropout Prediction Module

Provides interface for making predictions on new student data.
"""

import pandas as pd
import numpy as np
import joblib
from typing import Dict, Union, List, Optional
import logging

logger = logging.getLogger(__name__)


class DropoutPredictor:
    """
    Main class for making student dropout predictions.
    
    Provides end-to-end prediction pipeline from raw data to predictions.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the DropoutPredictor.
        
        Args:
            model_path (str): Path to the saved model artifacts
        """
        # Load model artifacts
        artifacts = joblib.load(model_path)
        self.model = artifacts['model']
        self.feature_names = artifacts.get('feature_names', [])
        self.model_name = artifacts.get('model_name', 'Unknown')
        
        # Create preprocessor and feature engineer for transformation
        from src.preprocessor import DataPreprocessor
        from src.feature_engineer import FeatureEngineer
        
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        
        # Feature configurations (must match training)
        self.CATEGORICAL_FEATURES = [
            'Gender', 'Internet_Access', 'Part_Time_Job',
            'Scholarship', 'Department', 'Parental_Education', 'Semester'
        ]
        
        self.NUMERICAL_FEATURES = [
            'Age', 'Family_Income', 'Study_Hours_per_Day', 'Attendance_Rate',
            'Assignment_Delay_Days', 'Travel_Time_Minutes', 'Stress_Index',
            'GPA', 'Semester_GPA', 'CGPA'
        ]
        
        self.ONE_HOT_FEATURES = ['Department', 'Semester']
        
        logger.info(f"DropoutPredictor initialized with model: {self.model_name}")
        logger.info(f"Expected features: {len(self.feature_names)}")
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the same preprocessing pipeline as training.
        
        Args:
            df (pd.DataFrame): Raw input data
            
        Returns:
            pd.DataFrame: Fully preprocessed data
        """
        # Handle missing values
        df = self.preprocessor.handle_missing_values(df)
        
        # Engineer features
        df = self.feature_engineer.engineer_features(df)
        
        # Encode categorical variables
        categorical_to_encode = [col for col in self.CATEGORICAL_FEATURES if col in df.columns]
        df = self.preprocessor.encode_categorical(df, categorical_to_encode)
        
        # One-hot encode
        one_hot_cols = [col for col in self.ONE_HOT_FEATURES if col in df.columns]
        if one_hot_cols:
            df = self.preprocessor.one_hot_encode(df, one_hot_cols)
        
        # Scale numerical features
        numerical_to_scale = self.NUMERICAL_FEATURES + self.feature_engineer.get_engineered_features()
        numerical_to_scale = [col for col in numerical_to_scale 
                             if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        if numerical_to_scale:
            df = self.preprocessor.scale_features(df, numerical_to_scale)
        
        return df
    
    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Align prediction data features with training features.
        
        Args:
            df (pd.DataFrame): Preprocessed data
            
        Returns:
            pd.DataFrame: Data with aligned features
        """
        # Create a DataFrame with all expected features
        aligned_df = pd.DataFrame(0, index=df.index, columns=self.feature_names)
        
        # Fill in values for features that exist
        for col in self.feature_names:
            if col in df.columns:
                aligned_df[col] = df[col].values
        
        # Fill any remaining NaN with 0
        aligned_df = aligned_df.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Select only numeric columns
        numeric_cols = [col for col in aligned_df.columns if pd.api.types.is_numeric_dtype(aligned_df[col])]
        aligned_df = aligned_df[numeric_cols]
        
        # Ensure we have exactly the expected features
        expected_features = [f for f in self.feature_names if f in aligned_df.columns]
        
        if len(expected_features) < len(self.feature_names):
            logger.warning(f"Missing {len(self.feature_names) - len(expected_features)} features. Using available features.")
        
        return aligned_df[expected_features]
    
    def predict(self, student_data: Union[pd.DataFrame, Dict]) -> Dict:
        """
        Make dropout predictions for students.
        
        Args:
            student_data: Single student data (dict) or multiple students (DataFrame)
            
        Returns:
            Dict: Prediction results
        """
        # Convert dict to DataFrame if necessary
        if isinstance(student_data, dict):
            student_data = pd.DataFrame([student_data])
        
        logger.info(f"Making predictions for {len(student_data)} student(s)...")
        
        try:
            # Apply the same preprocessing as training
            processed_df = self._preprocess_data(student_data)
            
            # Align features with what the model expects
            X = self._align_features(processed_df)
            
            logger.info(f"Preprocessed features: {X.shape[1]}")
            
            # Predict
            if hasattr(self.model, 'predict_proba'):
                predictions = self.model.predict(X)
                probabilities = self.model.predict_proba(X)[:, 1]
            else:
                predictions = self.model.predict(X)
                probabilities = predictions.astype(float)
            
            # Calculate risk levels
            risk_levels = np.where(probabilities >= 0.7, 'High',
                          np.where(probabilities >= 0.4, 'Medium', 'Low'))
            
            # Prepare results
            results = {
                'dropout_prediction': predictions.tolist(),
                'dropout_probability': probabilities.tolist(),
                'risk_level': risk_levels.tolist(),
                'n_samples': len(student_data)
            }
            
            # Summary statistics
            results['summary'] = {
                'predicted_dropouts': int(predictions.sum()),
                'dropout_rate': float(predictions.mean() * 100),
                'high_risk_count': int(np.sum(risk_levels == 'High')),
                'medium_risk_count': int(np.sum(risk_levels == 'Medium')),
                'low_risk_count': int(np.sum(risk_levels == 'Low'))
            }
            
            logger.info(f"Predictions complete. Dropout rate: {results['summary']['dropout_rate']:.1f}%")
            
            return results
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise
    
    def predict_single(self, student_data: Dict) -> Dict:
        """
        Predict dropout risk for a single student.
        
        Args:
            student_data (Dict): Student information
            
        Returns:
            Dict: Prediction result for single student
        """
        results = self.predict(student_data)
        
        single_result = {
            'will_dropout': bool(results['dropout_prediction'][0]),
            'dropout_probability': results['dropout_probability'][0],
            'risk_level': results['risk_level'][0]
        }
        
        return single_result
    
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict dropout risk for multiple students and return DataFrame.
        
        Args:
            df (pd.DataFrame): DataFrame with student data
            
        Returns:
            pd.DataFrame: Original data with prediction columns added
        """
        results = self.predict(df)
        
        df_result = df.copy()
        df_result['Dropout_Prediction'] = results['dropout_prediction']
        df_result['Dropout_Probability'] = results['dropout_probability']
        df_result['Risk_Level'] = results['risk_level']
        
        return df_result
    
    def get_risk_factors(self, student_data: Union[pd.DataFrame, Dict]) -> Dict:
        """
        Identify key risk factors for a student.
        
        Args:
            student_data: Student information
            
        Returns:
            Dict: Risk factors and their severity
        """
        risk_factors = {}
        
        # Convert to dict if DataFrame
        if isinstance(student_data, pd.DataFrame):
            student_data = student_data.iloc[0].to_dict()
        
        # Check various risk indicators
        if student_data.get('Attendance_Rate', 100) < 75:
            risk_factors['attendance'] = {
                'severity': 'high' if student_data.get('Attendance_Rate', 100) < 60 else 'medium',
                'message': f"Low attendance rate: {student_data['Attendance_Rate']}%"
            }
        
        if student_data.get('GPA', 4) < 2.0:
            risk_factors['academic'] = {
                'severity': 'high' if student_data.get('GPA', 4) < 1.5 else 'medium',
                'message': f"Low GPA: {student_data['GPA']}"
            }
        
        if student_data.get('Assignment_Delay_Days', 0) > 3:
            risk_factors['assignments'] = {
                'severity': 'high' if student_data.get('Assignment_Delay_Days', 0) > 7 else 'medium',
                'message': f"High assignment delays: {student_data['Assignment_Delay_Days']} days"
            }
        
        if student_data.get('Stress_Index', 0) > 7:
            risk_factors['stress'] = {
                'severity': 'high' if student_data.get('Stress_Index', 0) > 8 else 'medium',
                'message': f"High stress level: {student_data['Stress_Index']}"
            }
        
        if student_data.get('Part_Time_Job', 'No') == 'Yes' and student_data.get('Attendance_Rate', 100) < 80:
            risk_factors['work_study_balance'] = {
                'severity': 'medium',
                'message': "Working student with low attendance"
            }
        
        return risk_factors
    
    def generate_intervention_recommendations(self, student_data: Dict) -> List[str]:
        """
        Generate intervention recommendations based on risk factors.
        
        Args:
            student_data (Dict): Student information
            
        Returns:
            List[str]: List of recommendations
        """
        risk_factors = self.get_risk_factors(student_data)
        recommendations = []
        
        for factor, details in risk_factors.items():
            if factor == 'attendance':
                recommendations.append(
                    "Schedule attendance counseling and create an attendance improvement plan"
                )
            elif factor == 'academic':
                recommendations.append(
                    "Provide academic tutoring and mentoring support"
                )
            elif factor == 'assignments':
                recommendations.append(
                    "Implement time management workshops and assignment tracking"
                )
            elif factor == 'stress':
                recommendations.append(
                    "Refer to counseling services and stress management resources"
                )
            elif factor == 'work_study_balance':
                recommendations.append(
                    "Discuss flexible scheduling options and time management strategies"
                )
        
        if not recommendations:
            recommendations.append("Continue monitoring student progress")
        
        return recommendations