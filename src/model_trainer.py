"""
Model Training Module

Handles training, hyperparameter tuning, and model selection.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import (train_test_split, cross_val_score,
                                    StratifiedKFold, GridSearchCV, RandomizedSearchCV)
from sklearn.metrics import f1_score, recall_score, precision_score
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from typing import Dict, Tuple, Any, Optional
import logging
import joblib

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Class for training and optimizing dropout prediction models.
    
    Supports multiple algorithms with hyperparameter tuning.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize ModelTrainer.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_params = None
        
    def _init_models(self) -> Dict[str, Any]:
        """
        Initialize all models with default parameters.
        
        Returns:
            Dict[str, Any]: Dictionary of initialized models
        """
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                random_state=self.random_state
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=3,
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=self.random_state
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                num_leaves=31,
                class_weight='balanced',
                random_state=self.random_state,
                verbose=-1
            ),
            'CatBoost': CatBoostClassifier(
                iterations=200,
                depth=6,
                learning_rate=0.1,
                auto_class_weights='Balanced',  # FIXED: Use auto_class_weights instead of class_weights
                random_seed=self.random_state,
                verbose=0
            )
        }
        return models
    
    def handle_imbalance(self, X: np.ndarray, y: np.ndarray, 
                        method: str = 'smote_tomek') -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance using resampling techniques.
        
        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target vector
            method (str): Resampling method ('smote', 'smote_tomek')
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Resampled X and y
        """
        logger.info(f"Handling class imbalance using {method}")
        logger.info(f"Before balancing: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=self.random_state)
        elif method == 'smote_tomek':
            sampler = SMOTETomek(random_state=self.random_state)
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        logger.info(f"After balancing: {dict(zip(*np.unique(y_resampled, return_counts=True)))}")
        
        return X_resampled, y_resampled
    
    def train_single_model(self, model: Any, X_train: np.ndarray, 
                          y_train: np.ndarray, model_name: str) -> Any:
        """
        Train a single model.
        
        Args:
            model: Model instance
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training target
            model_name (str): Name of the model
            
        Returns:
            Trained model instance
        """
        logger.info(f"Training {model_name}...")
        model.fit(X_train, y_train)
        logger.info(f"✓ {model_name} trained successfully")
        return model
    
    def evaluate_model(self, model: Any, X_test: np.ndarray, 
                      y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate a trained model.
        
        Args:
            model: Trained model
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test target
            
        Returns:
            Dict[str, float]: Dictionary of evaluation metrics
        """
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        from sklearn.metrics import roc_auc_score, accuracy_score
        
        metrics = {
            'f1_score': f1_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'accuracy': accuracy_score(y_test, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        return metrics
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
        """
        Train and evaluate all models.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training target
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test target
            
        Returns:
            Dict[str, Dict]: Results for all models
        """
        models = self._init_models()
        results = {}
        
        for name, model in models.items():
            try:
                # Train
                trained_model = self.train_single_model(model, X_train, y_train, name)
                self.models[name] = trained_model
                
                # Evaluate on test set
                metrics = self.evaluate_model(trained_model, X_test, y_test)
                
                # Cross-validation (skip for CatBoost to avoid clone issue)
                if name != 'CatBoost':
                    try:
                        cv_scores = cross_val_score(trained_model, X_train, y_train, 
                                                   cv=3, scoring='f1', n_jobs=-1)
                        cv_mean = cv_scores.mean()
                        cv_std = cv_scores.std()
                    except Exception as e:
                        logger.warning(f"CV failed for {name}: {e}")
                        cv_mean = metrics['f1_score']
                        cv_std = 0.0
                else:
                    # For CatBoost, use test score as CV estimate
                    cv_mean = metrics['f1_score']
                    cv_std = 0.0
                
                results[name] = {
                    'model': trained_model,
                    'metrics': metrics,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std
                }
                
                logger.info(f"  F1: {metrics['f1_score']:.4f}, "
                           f"Recall: {metrics['recall']:.4f}, "
                           f"CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
                
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                continue
        
        self.results = results
        return results
    
    def tune_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray,
                     n_iter: int = 20) -> Dict[str, Any]:
        """
        Hyperparameter tuning for LightGBM.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training target
            n_iter (int): Number of iterations for random search
            
        Returns:
            Dict[str, Any]: Best parameters
        """
        logger.info("Starting LightGBM hyperparameter tuning...")
        
        param_distributions = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 8, 10, -1],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [15, 31, 63],
            'min_child_samples': [20, 50, 100],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0]
        }
        
        lgbm = LGBMClassifier(
            class_weight='balanced',
            random_state=self.random_state,
            verbose=-1
        )
        
        random_search = RandomizedSearchCV(
            lgbm, param_distributions,
            n_iter=n_iter, cv=3,
            scoring='f1',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        random_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {random_search.best_params_}")
        logger.info(f"Best CV F1 score: {random_search.best_score_:.4f}")
        
        self.best_params = random_search.best_params_
        self.best_model = random_search.best_estimator_
        self.best_model_name = 'LightGBM_Tuned'
        
        return random_search.best_params_
    
    def get_best_model(self, metric: str = 'f1_score') -> Tuple[Any, str]:
        """
        Get the best performing model based on a metric.
        
        Args:
            metric (str): Metric to use for comparison
            
        Returns:
            Tuple[Any, str]: Best model and its name
        """
        if not self.results:
            raise ValueError("No models trained. Call train_all_models() first.")
        
        best_score = -1
        best_model = None
        best_name = None
        
        for name, result in self.results.items():
            score = result['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_model = result['model']
                best_name = name
        
        logger.info(f"Best model: {best_name} ({metric}: {best_score:.4f})")
        
        return best_model, best_name
    
    def save_model(self, model: Any, filepath: str,
                  feature_names: list = None) -> None:
        """
        Save trained model to disk.
        
        Args:
            model: Trained model
            filepath (str): Path to save the model
            feature_names (list, optional): List of feature names
        """
        artifacts = {
            'model': model,
            'model_name': self.best_model_name,
            'best_params': self.best_params,
            'feature_names': feature_names
        }
        joblib.dump(artifacts, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> Any:
        """
        Load trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
            
        Returns:
            Loaded model
        """
        artifacts = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return artifacts['model']