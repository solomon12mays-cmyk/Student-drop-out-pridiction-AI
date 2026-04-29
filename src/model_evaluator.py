"""
Model Evaluation Module

Comprehensive evaluation of trained models with visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                            roc_curve, auc, precision_recall_curve)
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Class for evaluating trained dropout prediction models.
    
    Provides comprehensive metrics and visualization capabilities.
    """
    
    def __init__(self, model, feature_names: Optional[list] = None):
        """
        Initialize ModelEvaluator.
        
        Args:
            model: Trained model instance
            feature_names (list, optional): List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        self.y_pred = None
        self.y_pred_proba = None
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the model.
        
        Args:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predicted labels
        """
        self.y_pred = self.model.predict(X)
        if hasattr(self.model, 'predict_proba'):
            self.y_pred_proba = self.model.predict_proba(X)[:, 1]
        return self.y_pred
    
    def get_metrics(self, y_true: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true (np.ndarray): True labels
            
        Returns:
            Dict[str, float]: Dictionary of metrics
        """
        from sklearn.metrics import (accuracy_score, precision_score, 
                                    recall_score, f1_score, roc_auc_score)
        
        if self.y_pred is None:
            raise ValueError("No predictions available. Call predict() first.")
        
        metrics = {
            'accuracy': accuracy_score(y_true, self.y_pred),
            'precision': precision_score(y_true, self.y_pred),
            'recall': recall_score(y_true, self.y_pred),
            'f1_score': f1_score(y_true, self.y_pred)
        }
        
        if self.y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, self.y_pred_proba)
        
        return metrics
    
    def get_confusion_matrix(self, y_true: np.ndarray) -> np.ndarray:
        """
        Calculate confusion matrix.
        
        Args:
            y_true (np.ndarray): True labels
            
        Returns:
            np.ndarray: Confusion matrix
        """
        return confusion_matrix(y_true, self.y_pred)
    
    def plot_confusion_matrix(self, y_true: np.ndarray, 
                             figsize: tuple = (10, 8)) -> plt.Figure:
        """
        Plot confusion matrix heatmap.
        
        Args:
            y_true (np.ndarray): True labels
            figsize (tuple): Figure size
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        cm = self.get_confusion_matrix(y_true)
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Count heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['Not Dropped Out', 'Dropped Out'],
                   yticklabels=['Not Dropped Out', 'Dropped Out'])
        axes[0].set_title('Confusion Matrix (Counts)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Percentage heatmap
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues', ax=axes[1],
                   xticklabels=['Not Dropped Out', 'Dropped Out'],
                   yticklabels=['Not Dropped Out', 'Dropped Out'])
        axes[1].set_title('Confusion Matrix (Row %)', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(self, y_true: np.ndarray, figsize: tuple = (8, 6)) -> plt.Figure:
        """
        Plot ROC curve.
        
        Args:
            y_true (np.ndarray): True labels
            figsize (tuple): Figure size
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        if self.y_pred_proba is None:
            raise ValueError("Model does not support probability predictions")
        
        fpr, tpr, thresholds = roc_curve(y_true, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
               label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
               label='Random Classifier')
        
        # Find optimal threshold
        optimal_idx = np.argmax(tpr - fpr)
        ax.scatter(fpr[optimal_idx], tpr[optimal_idx], s=100, c='red',
                  label=f'Optimal Threshold ({thresholds[optimal_idx]:.2f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, 
                                    figsize: tuple = (8, 6)) -> plt.Figure:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true (np.ndarray): True labels
            figsize (tuple): Figure size
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        if self.y_pred_proba is None:
            raise ValueError("Model does not support probability predictions")
        
        precision, recall, thresholds = precision_recall_curve(y_true, self.y_pred_proba)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(recall, precision, color='blue', lw=2,
               label=f'PR curve (AUC = {pr_auc:.3f})')
        
        # Baseline
        baseline = y_true.sum() / len(y_true)
        ax.axhline(y=baseline, color='red', linestyle='--',
                  label=f'Baseline ({baseline:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the model.
        
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        if self.feature_names is None:
            raise ValueError("Feature names not provided")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_[0])
        else:
            raise ValueError("Model does not support feature importance")
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    
    def plot_feature_importance(self, top_n: int = 20, 
                                figsize: tuple = (12, 8)) -> plt.Figure:
        """
        Plot feature importance.
        
        Args:
            top_n (int): Number of top features to display
            figsize (tuple): Figure size
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        importance_df = self.get_feature_importance()
        importance_df = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = ['#e74c3c' if i > importance_df['Importance'].mean() 
                 else '#3498db' for i in importance_df['Importance']]
        
        bars = ax.barh(range(top_n), importance_df['Importance'], color=colors)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(importance_df['Feature'])
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar, val in zip(bars, importance_df['Importance']):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=10)
        
        plt.tight_layout()
        return fig
    
    def generate_report(self, y_true: np.ndarray) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            y_true (np.ndarray): True labels
            
        Returns:
            str: Classification report
        """
        return classification_report(y_true, self.y_pred, 
                                     target_names=['No Dropout', 'Dropout'])