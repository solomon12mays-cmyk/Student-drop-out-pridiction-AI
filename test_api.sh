#!/bin/bash

echo "========================================"
echo " Student Dropout Prediction API Test"
echo "========================================"
echo ""
echo "Sending test request..."
echo ""

curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }' | python -m json.tool

echo ""
echo "========================================"
echo " Test Complete!"
echo "========================================"