"""
Student Dropout Prediction Web Application
Run with: python app.py
"""

import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, jsonify

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

app = Flask(__name__)
app.secret_key = 'dropout-predictor-2024'

MODEL_PATH = Path('models/saved_models/dropout_predictor.pkl')
predictor = None

def load_model():
    global predictor
    try:
        if MODEL_PATH.exists():
            from src.predictor import DropoutPredictor
            predictor = DropoutPredictor(str(MODEL_PATH))
            logger.info("Model loaded!")
            return True
        return False
    except Exception as e:
        logger.error(f"Model load failed: {e}")
        return False

def get_algo_data():
    data = [
        {'id':'logistic_regression','name':'Logistic Regression','icon':'📈','color':'#4361ee','accuracy':79.95,'f1_score':57.54,'recall':74.95,'precision':46.69,'roc_auc':83.50,'training_time':45.2,'best_for':'Highest Recall - Finds most at-risk students','description':'Simple and interpretable algorithm.','pros':['Easy to understand','Fast training','High recall'],'cons':['Lower precision'],'params':{'C':1.0,'max_iter':1000},'confusion_matrix':{'TN':1367,'FP':162,'FN':118,'TP':353},'is_selected':False},
        {'id':'random_forest','name':'Random Forest','icon':'🌲','color':'#3f37c9','accuracy':78.50,'f1_score':53.20,'recall':50.32,'precision':56.43,'roc_auc':82.10,'training_time':12.7,'best_for':'Balanced Performance','description':'Ensemble of decision trees.','pros':['High accuracy','Resists overfitting'],'cons':['Slower predictions'],'params':{'n_estimators':200,'max_depth':15},'confusion_matrix':{'TN':1398,'FP':131,'FN':234,'TP':237},'is_selected':False},
        {'id':'gradient_boosting','name':'Gradient Boosting','icon':'📊','color':'#f72585','accuracy':79.95,'f1_score':52.00,'recall':45.65,'precision':60.39,'roc_auc':82.80,'training_time':96.5,'best_for':'High Precision','description':'Sequential learning algorithm.','pros':['High accuracy'],'cons':['Slow training'],'params':{'n_estimators':200},'confusion_matrix':{'TN':1404,'FP':125,'FN':256,'TP':215},'is_selected':False},
        {'id':'xgboost','name':'XGBoost','icon':'⚡','color':'#4cc9f0','accuracy':77.85,'f1_score':55.64,'recall':61.78,'precision':50.61,'roc_auc':81.90,'training_time':18.3,'best_for':'Fast Training + Good Recall','description':'Popular gradient boosting.','pros':['Fast','Accurate'],'cons':['Many parameters'],'params':{'n_estimators':200},'confusion_matrix':{'TN':1365,'FP':164,'FN':180,'TP':291},'is_selected':False},
        {'id':'lightgbm','name':'LightGBM','icon':'💡','color':'#f8961e','accuracy':80.00,'f1_score':53.64,'recall':49.26,'precision':58.88,'roc_auc':80.51,'training_time':10.5,'best_for':'Best Overall - Selected Model','description':'The selected model! Fast and accurate.','pros':['Very fast','High accuracy','Low memory'],'cons':['Can overfit'],'params':{'n_estimators':200,'max_depth':8},'confusion_matrix':{'TN':1367,'FP':162,'FN':239,'TP':232},'is_selected':True},
        {'id':'catboost','name':'CatBoost','icon':'🐱','color':'#7209b7','accuracy':79.75,'f1_score':49.49,'recall':41.61,'precision':61.06,'roc_auc':81.30,'training_time':15.8,'best_for':'Best Precision','description':'Auto-handles categorical data.','pros':['Auto categories'],'cons':['Slower inference'],'params':{'iterations':200},'confusion_matrix':{'TN':1409,'FP':120,'FN':275,'TP':196},'is_selected':False}
    ]
    return data
import logging
logging.getLogger('werkzeug').setLevel(logging.ERROR)
# ==================== ROUTES ====================
@app.route('/algorithm/<algo_id>')
def algorithm_detail(algo_id):
    """Algorithm detail page"""
    all_algo = get_algo_data()
    algo = next((a for a in all_algo if a['id'] == algo_id), None)
    if algo is None:
        return "Algorithm not found", 404
    
    algo_json = json.dumps(algo)
    return render_template('algorithm_detail.html', algo=algo, algo_json=algo_json)
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global predictor
    if predictor is None:
        load_model()
    try:
        student_data = {
            'Age': float(request.form.get('age', 20)),
            'Gender': request.form.get('gender', 'Male'),
            'Family_Income': float(request.form.get('family_income', 30000)),
            'Internet_Access': request.form.get('internet_access', 'Yes'),
            'Study_Hours_per_Day': float(request.form.get('study_hours', 3)),
            'Attendance_Rate': float(request.form.get('attendance_rate', 80)),
            'Assignment_Delay_Days': int(request.form.get('assignment_delay', 0)),
            'Travel_Time_Minutes': float(request.form.get('travel_time', 30)),
            'Part_Time_Job': request.form.get('part_time_job', 'No'),
            'Scholarship': request.form.get('scholarship', 'No'),
            'Stress_Index': float(request.form.get('stress_index', 5)),
            'GPA': float(request.form.get('gpa', 3.0)),
            'Semester_GPA': float(request.form.get('semester_gpa', 3.0)),
            'CGPA': float(request.form.get('cgpa', 3.0)),
            'Semester': request.form.get('semester', 'Year 1'),
            'Department': request.form.get('department', 'CS'),
            'Parental_Education': request.form.get('parental_education', 'Bachelor')
        }
        result = predictor.predict_single(student_data)
        prob = result['dropout_probability']
        if prob >= 0.7:
            risk_info = {'level': 'High', 'badge': 'bg-danger', 'icon': '🔴'}
        elif prob >= 0.4:
            risk_info = {'level': 'Medium', 'badge': 'bg-warning', 'icon': '🟡'}
        else:
            risk_info = {'level': 'Low', 'badge': 'bg-success', 'icon': '🟢'}
        return render_template('result.html', probability=prob, probability_pct=f"{prob*100:.1f}", risk_info=risk_info, student_data=student_data, gauge_value=min(int(prob*100), 100))
    except Exception as e:
        return render_template('result.html', error=str(e))

@app.route('/dashboard')
def dashboard():
    algo_data = get_algo_data()
    return render_template('dashboard.html', algo_json=json.dumps(algo_data))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    global predictor
    if predictor is None:
        load_model()
    try:
        data = request.get_json()
        result = predictor.predict_single(data)
        return jsonify({'success': True, 'prediction': {'dropout_probability': round(result['dropout_probability'], 4), 'will_dropout': result['will_dropout'], 'risk_level': 'High' if result['dropout_probability'] >= 0.7 else 'Medium' if result['dropout_probability'] >= 0.4 else 'Low'}})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)