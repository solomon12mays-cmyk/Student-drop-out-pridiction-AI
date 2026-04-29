"""
Student Dropout Prediction - API Test Script
Run: python test_api.py
"""

import requests
import json

# API endpoint
API_URL = "http://127.0.0.1:5000/api/predict"

# Test student data - Moderate risk
test_student = {
    "Age": 20,
    "Gender": "Male",
    "GPA": 2.0,
    "Attendance_Rate": 70,
    "Study_Hours_per_Day": 2,
    "Assignment_Delay_Days": 3,
    "Stress_Index": 6,
    "Travel_Time_Minutes": 30,
    "Family_Income": 30000,
    "Internet_Access": "Yes",
    "Part_Time_Job": "Yes",
    "Scholarship": "No",
    "Semester_GPA": 2.0,
    "CGPA": 2.2,
    "Semester": "Year 2",
    "Department": "CS",
    "Parental_Education": "High School"
}
# Add to test_api.py or run in Python
import requests

high_risk_student = {
    "Age": 19,
    "Gender": "Male",
    "GPA": 1.2,
    "Attendance_Rate": 45,
    "Study_Hours_per_Day": 1,
    "Assignment_Delay_Days": 10,
    "Stress_Index": 9,
    "Travel_Time_Minutes": 60,
    "Family_Income": 20000,
    "Internet_Access": "No",
    "Part_Time_Job": "Yes",
    "Scholarship": "No",
    "Semester_GPA": 1.0,
    "CGPA": 1.3,
    "Semester": "Year 3",
    "Department": "Engineering",
    "Parental_Education": "None"
}
low_risk_student = {
    "Age": 21,
    "Gender": "Female",
    "GPA": 3.8,
    "Attendance_Rate": 98,
    "Study_Hours_per_Day": 6,
    "Assignment_Delay_Days": 0,
    "Stress_Index": 2,
    "Travel_Time_Minutes": 15,
    "Family_Income": 80000,
    "Internet_Access": "Yes",
    "Part_Time_Job": "No",
    "Scholarship": "Yes",
    "Semester_GPA": 3.9,
    "CGPA": 3.85,
    "Semester": "Year 4",
    "Department": "CS",
    "Parental_Education": "PhD"
}

response = requests.post("http://127.0.0.1:5000/api/predict", json=low_risk_student)
print(response.json())
response = requests.post("http://127.0.0.1:5000/api/predict", json=high_risk_student)
print(response.json())

print("=" * 60)
print(" Student Dropout Prediction API Test")
print("=" * 60)
print(f"\n📤 Sending request to: {API_URL}")
print(f"\n📋 Student Data:")
for key, value in test_student.items():
    print(f"   {key}: {value}")

try:
    response = requests.post(API_URL, json=test_student, timeout=10)
    
    if response.status_code == 200:
        result = response.json()
        
        if result.get('success'):
            print("\n" + "=" * 60)
            print(" ✅ PREDICTION RESULT")
            print("=" * 60)
            
            pred = result['prediction']
            print(f"\n   Dropout Probability: {pred['dropout_probability']:.2%}")
            print(f"   Will Dropout: {pred['will_dropout']}")
            print(f"   Risk Level: {pred['risk_level']}")
            
            if result.get('risk_factors'):
                print(f"\n   ⚠️  Risk Factors ({len(result['risk_factors'])} found):")
                for factor in result['risk_factors']:
                    print(f"      - {factor['icon']} {factor['label']} [{factor['severity']}]")
            
            print(f"\n   📅 Timestamp: {result['timestamp']}")
            
        else:
            print(f"\n❌ API Error: {result.get('error', 'Unknown error')}")
    else:
        print(f"\n❌ HTTP Error: {response.status_code}")
        print(f"   Response: {response.text}")

except requests.exceptions.ConnectionError:
    print("\n❌ Connection Error!")
    print("   Make sure the Flask server is running:")
    print("   python app.py")
    
except Exception as e:
    print(f"\n❌ Error: {str(e)}")

print("\n" + "=" * 60)
print(" Test Complete")
print("=" * 60)