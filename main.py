"""
Student Dropout Prediction - Main Pipeline

Orchestrates the complete machine learning pipeline:
1. Data Loading & Exploration
2. Feature Engineering
3. Model Training
4. Model Evaluation
5. Prediction on New Data

Usage:
    python main.py --mode train
    python main.py --mode predict --input new_students.csv
    python main.py --mode evaluate
"""

import argparse
import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# Import project modules
from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.predictor import DropoutPredictor
from lightgbm import LGBMClassifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dropout_prediction.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class DropoutPredictionPipeline:
    """
    Main pipeline class for student dropout prediction.
    """
    
    def __init__(self, data_path: str = None, model_path: str = None):
        """Initialize the pipeline."""
        self.data_path = Path(data_path) if data_path else Path('data/raw/student_dropout_dataset_v3.csv')
        self.model_path = Path(model_path) if model_path else Path('models/saved_models/dropout_predictor.pkl')
        self.processed_data_path = Path('data/processed/processed_data.pkl')
        
        # Create directories
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
        Path('logs').mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.data_loader = DataLoader(self.data_path)
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.model_trainer = ModelTrainer(random_state=42)
        self.evaluator = None
        self.predictor = None
        
        # Data holders
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_balanced = None
        self.y_train_balanced = None
        self.feature_names = None
        
        # Feature configurations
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
        
        self.TARGET = 'Dropout'
        self.ID_COL = 'Student_ID'
        
    def load_data(self) -> pd.DataFrame:
        """Step 1: Load and validate the dataset."""
        logger.info("=" * 60)
        logger.info("STEP 1: LOADING DATA")
        logger.info("=" * 60)
        
        self.df = self.data_loader.load_and_validate()
        
        info = self.data_loader.get_basic_info()
        logger.info(f"\n📊 Dataset Summary:")
        logger.info(f"   - Samples: {info['n_samples']:,}")
        logger.info(f"   - Features: {info['n_features']}")
        logger.info(f"   - Categorical: {info['n_categorical']}")
        logger.info(f"   - Numerical: {info['n_numerical']}")
        logger.info(f"   - Missing values: {info['missing_values']}")
        
        dropout_rate = self.df[self.TARGET].mean() * 100
        logger.info(f"\n🎯 Target Distribution:")
        logger.info(f"   - Dropout Rate: {dropout_rate:.2f}%")
        logger.info(f"   - Non-Dropouts: {len(self.df) - self.df[self.TARGET].sum():,}")
        logger.info(f"   - Dropouts: {self.df[self.TARGET].sum():,}")
        
        return self.df
    
    def preprocess_and_engineer(self) -> pd.DataFrame:
        """Step 2: Preprocess data and create features."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: PREPROCESSING & FEATURE ENGINEERING")
        logger.info("=" * 60)
        
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Handle missing values
        logger.info("\n📌 Handling missing values...")
        self.df = self.preprocessor.handle_missing_values(self.df)
        missing_after = self.df.isnull().sum().sum()
        logger.info(f"   Remaining missing values: {missing_after}")
        
        # Feature engineering
        logger.info("\n📌 Creating engineered features...")
        self.df = self.feature_engineer.engineer_features(self.df)
        engineered_count = len(self.feature_engineer.get_engineered_features())
        logger.info(f"   Created {engineered_count} new features")
        
        # Encode categorical variables
        logger.info("\n📌 Encoding categorical variables...")
        categorical_to_encode = [col for col in self.CATEGORICAL_FEATURES if col in self.df.columns]
        self.df = self.preprocessor.encode_categorical(self.df, categorical_to_encode)  # FIXED: added self.df
        
        # One-hot encode
        one_hot_cols = [col for col in self.ONE_HOT_FEATURES if col in self.df.columns]
        if one_hot_cols:
            logger.info("\n📌 One-hot encoding...")
            self.df = self.preprocessor.one_hot_encode(self.df, one_hot_cols)
        
        # Scale numerical features
        logger.info("\n📌 Scaling numerical features...")
        numerical_to_scale = self.NUMERICAL_FEATURES + self.feature_engineer.get_engineered_features()
        numerical_to_scale = [col for col in numerical_to_scale if col in self.df.columns 
                             and pd.api.types.is_numeric_dtype(self.df[col])]
        if numerical_to_scale:
            self.df = self.preprocessor.scale_features(self.df, numerical_to_scale)
        
        logger.info(f"\n✅ Preprocessing complete. Final shape: {self.df.shape}")
        
        return self.df
    
    def prepare_training_data(self, test_size: float = 0.2):
        """Step 3: Prepare data for model training."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: PREPARING TRAINING DATA")
        logger.info("=" * 60)
        
        if self.df is None:
            raise ValueError("Data not processed. Call preprocess_and_engineer() first.")
        
        # Select only numeric columns
        exclude_cols = [self.TARGET, self.ID_COL]
        numeric_cols = [col for col in self.df.columns 
                       if col not in exclude_cols and pd.api.types.is_numeric_dtype(self.df[col])]
        
        self.feature_names = numeric_cols
        
        X = self.df[self.feature_names].copy()
        y = self.df[self.TARGET].copy()
        
        # Handle NaN and infinite values
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        logger.info(f"Feature matrix shape: {X.shape}")
        logger.info(f"Number of features: {len(self.feature_names)}")
        logger.info(f"All features are numeric: {all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns)}")
        
        # Split data
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        logger.info(f"\n📊 Data Split:")
        logger.info(f"   - Training: {self.X_train.shape[0]:,} samples")
        logger.info(f"   - Testing:  {self.X_test.shape[0]:,} samples")
        
        # Handle class imbalance
        logger.info("\n📌 Handling class imbalance...")
        self.X_train_balanced, self.y_train_balanced = self.model_trainer.handle_imbalance(
            self.X_train.values, self.y_train.values, method='smote_tomek'
        )
        
        self.X_train_balanced = pd.DataFrame(self.X_train_balanced, columns=self.feature_names)
        self.y_train_balanced = pd.Series(self.y_train_balanced)
        
        # Save processed data
        processed_data = {
            'X_train': self.X_train,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_test': self.y_test,
            'X_train_balanced': self.X_train_balanced,
            'y_train_balanced': self.y_train_balanced,
            'feature_names': self.feature_names
        }
        joblib.dump(processed_data, self.processed_data_path)
        logger.info(f"✅ Processed data saved to {self.processed_data_path}")
    
    def train_models(self):
        """Step 4: Train and evaluate models."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: MODEL TRAINING")
        logger.info("=" * 60)
        
        if self.X_train is None:
            raise ValueError("Training data not prepared. Call prepare_training_data() first.")
        
        logger.info("\n📌 Training all models...")
        results = self.model_trainer.train_all_models(
            self.X_train_balanced.values,
            self.y_train_balanced.values,
            self.X_test.values,
            self.y_test.values
        )
        
        # Display results
        logger.info("\n" + "=" * 60)
        logger.info("MODEL COMPARISON")
        logger.info("=" * 60)
        logger.info(f"{'Model':<25} {'F1':>8} {'Recall':>8} {'Precision':>8} {'CV F1':>10}")
        logger.info("-" * 60)
        
        for name, result in results.items():
            metrics = result['metrics']
            logger.info(f"{name:<25} {metrics['f1_score']:>8.4f} {metrics['recall']:>8.4f} "
                       f"{metrics['precision']:>8.4f} {result['cv_mean']:>8.4f}±{result['cv_std']:.4f}")
        
        best_model, best_name = self.model_trainer.get_best_model(metric='f1_score')
        logger.info(f"\n🏆 Best Model: {best_name}")
        
        # Hyperparameter tuning
        logger.info("\n📌 Hyperparameter tuning for LightGBM...")
        try:
            best_params = self.model_trainer.tune_lightgbm(
                self.X_train_balanced.values,
                self.y_train_balanced.values,
                n_iter=10
            )
        except Exception as e:
            logger.warning(f"Hyperparameter tuning skipped: {e}")
            logger.info("Using default LightGBM parameters.")
            self.model_trainer.best_model = LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                num_leaves=31, class_weight='balanced',
                random_state=42, verbose=-1
            )
            self.model_trainer.best_model.fit(
                self.X_train_balanced.values, 
                self.y_train_balanced.values
            )
            self.model_trainer.best_model_name = 'LightGBM_Default'
            self.model_trainer.best_params = {}
        
        # Save model
        self.model_trainer.save_model(
            self.model_trainer.best_model,
            self.model_path,
            self.feature_names
        )
        logger.info(f"✅ Best model saved to {self.model_path}")
    
    def evaluate_model(self):
        """Step 5: Comprehensive model evaluation."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: MODEL EVALUATION")
        logger.info("=" * 60)
        
        if self.model_trainer.best_model is None:
            if self.model_path.exists():
                self.model_trainer.best_model = self.model_trainer.load_model(self.model_path)
            else:
                raise ValueError("No trained model found.")
        
        self.evaluator = ModelEvaluator(self.model_trainer.best_model, self.feature_names)
        y_pred = self.evaluator.predict(self.X_test.values)
        metrics = self.evaluator.get_metrics(self.y_test.values)
        
        logger.info("\n📊 Model Performance Metrics:")
        logger.info("-" * 40)
        for metric, value in metrics.items():
            logger.info(f"   {metric:<15}: {value:.4f}")
        
        logger.info("\n📋 Classification Report:")
        logger.info("\n" + self.evaluator.generate_report(self.y_test.values))
        
        cm = self.evaluator.get_confusion_matrix(self.y_test.values)
        tn, fp, fn, tp = cm.ravel()
        logger.info("\n📊 Confusion Matrix:")
        logger.info(f"   True Negatives:  {tn:>6,}")
        logger.info(f"   False Positives: {fp:>6,}")
        logger.info(f"   False Negatives: {fn:>6,}")
        logger.info(f"   True Positives:  {tp:>6,}")
        
        try:
            importance_df = self.evaluator.get_feature_importance()
            logger.info("\n📈 Top 10 Most Important Features:")
            for i, row in importance_df.head(10).iterrows():
                logger.info(f"   {i+1:>2}. {row['Feature']:<40} {row['Importance']:.4f}")
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
        
        logger.info("\n✅ Evaluation complete!")
        return metrics
    
    def predict_new_data(self, input_path: str, output_path: str = None):
        """Step 6: Make predictions on new data."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 6: MAKING PREDICTIONS")
        logger.info("=" * 60)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}.")
        
        self.predictor = DropoutPredictor(str(self.model_path))
        
        new_data = pd.read_csv(input_path)
        logger.info(f"📌 Loaded {len(new_data):,} records from {input_path}")
        
        results_df = self.predictor.predict_batch(new_data)
        
        summary = {
            'total': len(results_df),
            'predicted_dropouts': int(results_df['Dropout_Prediction'].sum()),
            'high_risk': int((results_df['Risk_Level'] == 'High').sum()),
            'medium_risk': int((results_df['Risk_Level'] == 'Medium').sum()),
            'low_risk': int((results_df['Risk_Level'] == 'Low').sum())
        }
        
        logger.info("\n📊 Prediction Summary:")
        logger.info(f"   Total Students:      {summary['total']:,}")
        logger.info(f"   Predicted Dropouts:  {summary['predicted_dropouts']:,} "
                   f"({summary['predicted_dropouts']/summary['total']*100:.1f}%)")
        logger.info(f"   High Risk:           {summary['high_risk']:,}")
        logger.info(f"   Medium Risk:         {summary['medium_risk']:,}")
        logger.info(f"   Low Risk:            {summary['low_risk']:,}")
        
        if output_path:
            results_df.to_csv(output_path, index=False)
            logger.info(f"✅ Predictions saved to {output_path}")
        
        return results_df
    
    def predict_single_student(self):
        """Interactive single student prediction."""
        logger.info("\n" + "=" * 60)
        logger.info("SINGLE STUDENT PREDICTION")
        logger.info("=" * 60)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}.")
        
        self.predictor = DropoutPredictor(str(self.model_path))
        
        print("\n📝 Enter student information:")
        print("-" * 40)
        
        student_data = {
            'Age': float(input("Age (default 20): ") or 20),
            'Gender': input("Gender (Male/Female, default Male): ") or 'Male',
            'Family_Income': float(input("Family Income (default 30000): ") or 30000),
            'Internet_Access': input("Internet Access (Yes/No, default Yes): ") or 'Yes',
            'Study_Hours_per_Day': float(input("Study Hours per Day (default 3): ") or 3),
            'Attendance_Rate': float(input("Attendance Rate % (default 80): ") or 80),
            'Assignment_Delay_Days': int(input("Assignment Delay days (default 0): ") or 0),
            'Travel_Time_Minutes': float(input("Travel Time minutes (default 30): ") or 30),
            'Part_Time_Job': input("Part-Time Job (Yes/No, default No): ") or 'No',
            'Scholarship': input("Scholarship (Yes/No, default No): ") or 'No',
            'Stress_Index': float(input("Stress Index 0-10 (default 5): ") or 5),
            'GPA': float(input("GPA 0-4 (default 3.0): ") or 3.0),
            'Semester_GPA': float(input("Semester GPA (default 3.0): ") or 3.0),
            'CGPA': float(input("CGPA (default 3.0): ") or 3.0),
            'Semester': input("Semester e.g. Year 1 (default Year 1): ") or 'Year 1',
            'Department': input("Department (default CS): ") or 'CS',
            'Parental_Education': input("Parental Education (default Bachelor): ") or 'Bachelor'
        }
        
        result = self.predictor.predict_single(student_data)
        risk_factors = self.predictor.get_risk_factors(student_data)
        recommendations = self.predictor.generate_intervention_recommendations(student_data)
        
        print("\n" + "=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)
        print(f"\n🎯 Dropout Probability: {result['dropout_probability']:.2%}")
        print(f"⚠️  Risk Level: {result['risk_level']}")
        
        if result['will_dropout']:
            print("\n🔴 WARNING: Student is at risk of dropping out!")
        else:
            print("\n🟢 Student appears to be on track.")
        
        if risk_factors:
            print("\n📊 Key Risk Factors:")
            for factor, details in risk_factors.items():
                print(f"   • {details['message']} [{details['severity']}]")
        
        if recommendations:
            print("\n💡 Recommendations:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec}")
        
        print("\n" + "=" * 60)
        return result
    
    def run_full_pipeline(self):
        """Run the complete training pipeline."""
        logger.info("\n" + "🚀" * 30)
        logger.info("STARTING FULL TRAINING PIPELINE")
        logger.info("🚀" * 30 + "\n")
        
        try:
            self.load_data()
            self.preprocess_and_engineer()
            self.prepare_training_data()
            self.train_models()
            self.evaluate_model()
            
            logger.info("\n" + "✅" * 30)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("✅" * 30 + "\n")
            
        except Exception as e:
            logger.error(f"\n❌ Pipeline failed: {str(e)}")
            raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Student Dropout Prediction System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train
  python main.py --mode evaluate
  python main.py --mode predict --input new_students.csv --output predictions.csv
  python main.py --mode interactive
        """
    )
    
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'evaluate', 'predict', 'interactive'])
    parser.add_argument('--data', type=str, default='data/raw/student_dropout_dataset_v3.csv')
    parser.add_argument('--model', type=str, default='models/saved_models/dropout_predictor.pkl')
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str)
    
    args = parser.parse_args()
    
    pipeline = DropoutPredictionPipeline(data_path=args.data, model_path=args.model)
    
    try:
        if args.mode == 'train':
            pipeline.run_full_pipeline()
        elif args.mode == 'evaluate':
            if not pipeline.model_path.exists():
                logger.error("No trained model found. Run training first.")
                sys.exit(1)
            pipeline.load_data()
            pipeline.preprocess_and_engineer()
            pipeline.prepare_training_data()
            pipeline.model_trainer.best_model = pipeline.model_trainer.load_model(pipeline.model_path)
            pipeline.evaluate_model()
        elif args.mode == 'predict':
            if not args.input:
                parser.error("--input is required for predict mode")
            pipeline.predict_new_data(args.input, args.output)
        elif args.mode == 'interactive':
            pipeline.predict_single_student()
    except KeyboardInterrupt:
        logger.info("\n⚠️  Pipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Error: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()