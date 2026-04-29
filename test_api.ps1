# Student Dropout Prediction API Test Script
# Run: .\test_api.ps1

$body = @{
    Age = 20
    Gender = "Male"
    GPA = 2.0
    Attendance_Rate = 70
    Study_Hours_per_Day = 2
    Assignment_Delay_Days = 3
    Stress_Index = 6
    Travel_Time_Minutes = 30
    Family_Income = 30000
    Internet_Access = "Yes"
    Part_Time_Job = "Yes"
    Scholarship = "No"
    Semester_GPA = 2.0
    CGPA = 2.2
    Semester = "Year 2"
    Department = "CS"
    Parental_Education = "High School"
} | ConvertTo-Json

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " Student Dropout Prediction API Test" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Sending request to http://127.0.0.1:5000/api/predict..." -ForegroundColor Yellow
Write-Host ""

try {
    $response = Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" `
        -Method POST `
        -ContentType "application/json" `
        -Body $body

    Write-Host "✅ API Response:" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Gray
    $response | ConvertTo-Json -Depth 5
    Write-Host "========================================" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "📊 Summary:" -ForegroundColor Cyan
    Write-Host "   Dropout Probability: $($response.prediction.dropout_probability)" -ForegroundColor White
    Write-Host "   Will Dropout: $($response.prediction.will_dropout)" -ForegroundColor White
    Write-Host "   Risk Level: $($response.prediction.risk_level)" -ForegroundColor White

} catch {
    Write-Host "❌ Error: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Make sure the Flask server is running: python app.py" -ForegroundColor Yellow
}