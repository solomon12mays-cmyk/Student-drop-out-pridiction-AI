"""
Student Dropout Prediction System

A machine learning system for predicting student dropout risk
using academic, demographic, and behavioral features.
"""

__version__ = '1.0.0'
__author__ = 'ML Team'

from .data_loader import DataLoader
from .preprocessor import DataPreprocessor
from .feature_engineer import FeatureEngineer
from .model_trainer import ModelTrainer
from .model_evaluator import ModelEvaluator
from .predictor import DropoutPredictor

__all__ = [
    'DataLoader',
    'DataPreprocessor', 
    'FeatureEngineer',
    'ModelTrainer',
    'ModelEvaluator',
    'DropoutPredictor'
]