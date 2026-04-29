/**
 * Student Dropout Predictor - Main JavaScript
 */

document.addEventListener('DOMContentLoaded', function() {
    
    // Initialize Bootstrap tooltips
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (el) {
        return new bootstrap.Tooltip(el);
    });
    
    // Stress index slider live update
    const stressSlider = document.querySelector('input[name="stress_index"]');
    if (stressSlider) {
        const stressValue = document.getElementById('stressValue');
        stressSlider.addEventListener('input', function() {
            if (stressValue) {
                const val = parseFloat(this.value);
                stressValue.textContent = val;
                
                // Dynamic color based on stress level
                if (val >= 7) {
                    stressValue.style.color = '#dc3545';
                    stressValue.style.fontWeight = 'bold';
                    stressValue.innerHTML = val + ' ⚠️ High';
                } else if (val >= 4) {
                    stressValue.style.color = '#ffc107';
                    stressValue.style.fontWeight = 'normal';
                    stressValue.innerHTML = val + ' Medium';
                } else {
                    stressValue.style.color = '#28a745';
                    stressValue.style.fontWeight = 'normal';
                    stressValue.innerHTML = val + ' Low';
                }
            }
        });
    }
    
    // Form validation
    const form = document.getElementById('predictionForm');
    if (form) {
        form.addEventListener('submit', function(e) {
            const gpa = parseFloat(this.querySelector('[name="gpa"]').value);
            const attendance = parseFloat(this.querySelector('[name="attendance_rate"]').value);
            const age = parseFloat(this.querySelector('[name="age"]').value);
            
            let errors = [];
            
            if (isNaN(gpa) || gpa < 0 || gpa > 4.0) {
                errors.push('GPA must be between 0.0 and 4.0');
            }
            if (isNaN(attendance) || attendance < 0 || attendance > 100) {
                errors.push('Attendance rate must be between 0 and 100');
            }
            if (isNaN(age) || age < 15 || age > 100) {
                errors.push('Age must be between 15 and 100');
            }
            
            if (errors.length > 0) {
                e.preventDefault();
                alert('Please fix the following errors:\n\n' + errors.join('\n'));
                return false;
            }
            
            // Show loading state
            const submitBtn = this.querySelector('button[type="submit"]');
            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing...';
            }
        });
    }
    
    // Result page animations
    const riskFactors = document.querySelectorAll('.risk-factor');
    riskFactors.forEach((factor, index) => {
        factor.style.animation = `fadeIn 0.5s ease ${index * 0.1}s both`;
    });
    
    // Copy prediction to clipboard
    const copyBtn = document.getElementById('copyResult');
    if (copyBtn) {
        copyBtn.addEventListener('click', function() {
            const resultText = document.getElementById('resultSummary').innerText;
            navigator.clipboard.writeText(resultText).then(() => {
                copyBtn.innerHTML = '<i class="fas fa-check me-2"></i>Copied!';
                setTimeout(() => {
                    copyBtn.innerHTML = '<i class="fas fa-copy me-2"></i>Copy Result';
                }, 2000);
            });
        });
    }
    
    // Print result
    const printBtn = document.getElementById('printResult');
    if (printBtn) {
        printBtn.addEventListener('click', function() {
            window.print();
        });
    }
});

// Loading spinner functions
function showLoading() {
    const overlay = document.createElement('div');
    overlay.className = 'spinner-overlay';
    overlay.innerHTML = `
        <div class="text-center">
            <div class="spinner-border text-primary" style="width: 4rem; height: 4rem;" role="status">
                <span class="visually-hidden">Loading...</span>
            </div>
            <h5 class="mt-3 text-white">Analyzing Student Data...</h5>
        </div>
    `;
    document.body.appendChild(overlay);
}

function hideLoading() {
    const overlay = document.querySelector('.spinner-overlay');
    if (overlay) {
        overlay.remove();
    }
}

// API call function for async predictions
async function predictAsync(data) {
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.success) {
            return result;
        } else {
            throw new Error(result.error || 'Prediction failed');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        throw error;
    }
}