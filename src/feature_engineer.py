"""
Feature Engineering Module

Creates new features from existing ones to improve model performance.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Class for creating engineered features for the dropout prediction model.
    
    Creates academic, behavioral, and risk-related features.
    """
    
    def __init__(self):
        """Initialize the FeatureEngineer."""
        self.engineered_features = []
        
    def create_academic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create academic-related features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with academic features added
        """
        df_new = df.copy()
        academic_features = []
        
        # GPA Trend (difference between current semester and cumulative)
        if 'Semester_GPA' in df.columns and 'CGPA' in df.columns:
            df_new['GPA_Trend'] = df_new['Semester_GPA'] - df_new['CGPA']
            academic_features.append('GPA_Trend')
            
            # GPA Ratio (how current semester compares to overall)
            df_new['GPA_Ratio'] = df_new['Semester_GPA'] / (df_new['CGPA'] + 0.01)
            academic_features.append('GPA_Ratio')
        
        # Study Efficiency (GPA per study hour)
        if 'GPA' in df.columns and 'Study_Hours_per_Day' in df.columns:
            df_new['Study_Efficiency'] = df_new['GPA'] / (df_new['Study_Hours_per_Day'] + 0.01)
            academic_features.append('Study_Efficiency')
        
        # Course Load Indicator (based on study hours)
        if 'Study_Hours_per_Day' in df.columns:
            df_new['Heavy_Course_Load'] = (df_new['Study_Hours_per_Day'] > 6).astype(int)
            academic_features.append('Heavy_Course_Load')
        
        logger.info(f"Created {len(academic_features)} academic features: {academic_features}")
        self.engineered_features.extend(academic_features)
        
        return df_new
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create behavioral-related features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with behavioral features added
        """
        df_new = df.copy()
        behavioral_features = []
        
        # Total time commitment (study + travel)
        if 'Study_Hours_per_Day' in df.columns and 'Travel_Time_Minutes' in df.columns:
            df_new['Total_Time_Commitment'] = (df_new['Study_Hours_per_Day'] + 
                                                df_new['Travel_Time_Minutes'] / 60)
            behavioral_features.append('Total_Time_Commitment')
        
        # Assignment delay indicator
        if 'Assignment_Delay_Days' in df.columns:
            df_new['Is_Late_Submitter'] = (df_new['Assignment_Delay_Days'] > 3).astype(int)
            df_new['Chronic_Late_Submitter'] = (df_new['Assignment_Delay_Days'] > 7).astype(int)
            behavioral_features.extend(['Is_Late_Submitter', 'Chronic_Late_Submitter'])
        
        # Attendance indicators
        if 'Attendance_Rate' in df.columns:
            df_new['Poor_Attendance'] = (df_new['Attendance_Rate'] < 70).astype(int)
            df_new['Excellent_Attendance'] = (df_new['Attendance_Rate'] >= 90).astype(int)
            behavioral_features.extend(['Poor_Attendance', 'Excellent_Attendance'])
        
        logger.info(f"Created {len(behavioral_features)} behavioral features: {behavioral_features}")
        self.engineered_features.extend(behavioral_features)
        
        return df_new
    
    def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create risk-related features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with risk features added
        """
        df_new = df.copy()
        risk_features = []
        
        # Individual risk indicators
        risk_columns = []
        
        if 'Assignment_Delay_Days' in df.columns:
            df_new['Assignment_Risk'] = (df_new['Assignment_Delay_Days'] > 3).astype(int)
            risk_columns.append('Assignment_Risk')
        
        if 'Attendance_Rate' in df.columns:
            df_new['Attendance_Risk'] = (df_new['Attendance_Rate'] < 75).astype(int)
            risk_columns.append('Attendance_Risk')
        
        if 'Stress_Index' in df.columns:
            df_new['Stress_Risk'] = (df_new['Stress_Index'] > 7).astype(int)
            risk_columns.append('Stress_Risk')
        
        if 'GPA' in df.columns:
            df_new['Academic_Risk'] = (df_new['GPA'] < 2.0).astype(int)
            risk_columns.append('Academic_Risk')
        
        # Combined risk score (sum of all risk indicators)
        if risk_columns:
            df_new['Risk_Score'] = df_new[risk_columns].sum(axis=1)
            risk_features.append('Risk_Score')
            
            # High risk flag
            df_new['High_Risk'] = (df_new['Risk_Score'] >= 2).astype(int)
            risk_features.append('High_Risk')
        
        risk_features.extend(risk_columns)
        
        logger.info(f"Created {len(risk_features)} risk features: {risk_features}")
        self.engineered_features.extend(risk_features)
        
        return df_new
    
    def create_demographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create demographic-related features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with demographic features added
        """
        df_new = df.copy()
        demographic_features = []
        
        # Age groups
        if 'Age' in df.columns:
            df_new['Age_Group'] = pd.cut(df_new['Age'], 
                                          bins=[0, 20, 23, 30], 
                                          labels=['Young', 'Mid', 'Senior'])
            demographic_features.append('Age_Group')
        
        # Financial burden
        if all(col in df.columns for col in ['Family_Income', 'Scholarship']):
            df_new['Financial_Burden'] = ((df_new['Family_Income'] < 30000) & 
                                           (df_new['Scholarship'] == 'No')).astype(int)
            demographic_features.append('Financial_Burden')
        
        # Semester progress
        if 'Semester' in df.columns:
            df_new['Semester_Number'] = df_new['Semester'].str.extract('(\d+)').astype(int)
            df_new['Is_Final_Year'] = (df_new['Semester_Number'] >= 7).astype(int)
            df_new['Is_First_Year'] = (df_new['Semester_Number'] <= 2).astype(int)
            demographic_features.extend(['Semester_Number', 'Is_Final_Year', 'Is_First_Year'])
        
        # Working student indicator
        if 'Part_Time_Job' in df.columns and 'Travel_Time_Minutes' in df.columns:
            df_new['Working_Student_Commute'] = ((df_new['Part_Time_Job'] == 'Yes') & 
                                                  (df_new['Travel_Time_Minutes'] > 30)).astype(int)
            demographic_features.append('Working_Student_Commute')
        
        logger.info(f"Created {len(demographic_features)} demographic features: {demographic_features}")
        self.engineered_features.extend(demographic_features)
        
        return df_new
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between existing variables.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with interaction features added
        """
        df_new = df.copy()
        interaction_features = []
        
        # Stress and Attendance interaction
        if 'Stress_Index' in df.columns and 'Attendance_Rate' in df.columns:
            df_new['Stress_Attendance_Index'] = (df_new['Stress_Index'] * 
                                                  (100 - df_new['Attendance_Rate']))
            interaction_features.append('Stress_Attendance_Index')
        
        # Study hours and GPA interaction
        if 'Study_Hours_per_Day' in df.columns and 'GPA' in df.columns:
            df_new['Study_GPA_Product'] = df_new['Study_Hours_per_Day'] * df_new['GPA']
            interaction_features.append('Study_GPA_Product')
        
        # Age and academic standing
        if 'Age' in df.columns and 'GPA' in df.columns:
            df_new['Age_GPA_Interaction'] = df_new['Age'] * df_new['GPA']
            interaction_features.append('Age_GPA_Interaction')
        
        logger.info(f"Created {len(interaction_features)} interaction features: {interaction_features}")
        self.engineered_features.extend(interaction_features)
        
        return df_new
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute full feature engineering pipeline.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with all engineered features
        """
        logger.info("Starting feature engineering pipeline...")
        logger.info(f"Initial shape: {df.shape}")
        
        # Create all feature categories
        df = self.create_academic_features(df)
        df = self.create_behavioral_features(df)
        df = self.create_risk_features(df)
        df = self.create_demographic_features(df)
        df = self.create_interaction_features(df)
        
        logger.info(f"Final shape: {df.shape}")
        logger.info(f"Total engineered features created: {len(self.engineered_features)}")
        
        return df
    
    def get_engineered_features(self) -> List[str]:
        """
        Get list of all engineered feature names.
        
        Returns:
            List[str]: List of engineered feature names
        """
        return self.engineered_features