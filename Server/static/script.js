const API_URL = 'http://localhost:5000';
let currentFile = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkServerHealth();
    setupDragAndDrop();
    setupFileInput();
});

// Check server health
async function checkServerHealth() {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        
        if (data.status === 'ok') {
            document.getElementById('status-icon').classList.add('online');
            document.getElementById('status-text').textContent = 'Server Online';
            
            let deviceText = data.device || 'CPU';
            if (data.optimal_threshold) {
                deviceText += ` | Threshold: ${data.optimal_threshold.toFixed(2)}`;
            }
            document.getElementById('device-info').textContent = deviceText;
            
            if (!data.model_loaded) {
                showToast('Model loading...', 'warning');
            } else {
                showToast('Model ready!', 'success');
            }
        }
    } catch (error) {
        document.getElementById('status-icon').classList.add('offline');
        document.getElementById('status-text').textContent = 'Server Offline';
        showToast('Cannot connect to server. Please start: python model_server.py --preload', 'error');
    }
}

// Setup drag and drop
function setupDragAndDrop() {
    const uploadArea = document.getElementById('uploadArea');
    
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, preventDefaults, false);
    });
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => {
            uploadArea.classList.add('drag-over');
        }, false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => {
            uploadArea.classList.remove('drag-over');
        }, false);
    });
    
    uploadArea.addEventListener('drop', handleDrop, false);
}

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;
    
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

// Setup file input
function setupFileInput() {
    const fileInput = document.getElementById('fileInput');
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });
}

// Handle file selection
function handleFile(file) {
    if (!file.name.endsWith('.json')) {
        showToast('Please select a JSON file', 'error');
        return;
    }
    
    currentFile = file;
    
    // Show file info
    document.getElementById('fileInfo').style.display = 'flex';
    document.getElementById('fileName').textContent = file.name;
    document.getElementById('fileSize').textContent = formatFileSize(file.size);
    document.getElementById('predictBtn').disabled = false;
    
    showToast(`File "${file.name}" loaded successfully`, 'success');
}

// Clear file
function clearFile() {
    currentFile = null;
    document.getElementById('fileInfo').style.display = 'none';
    document.getElementById('predictBtn').disabled = true;
    document.getElementById('fileInput').value = '';
    document.getElementById('resultsSection').style.display = 'none';
}

// Predict file
async function predictFile() {
    if (!currentFile) return;
    
    // Show loading
    document.getElementById('loadingOverlay').classList.add('show');
    
    try {
        // Read file
        const fileContent = await currentFile.text();
        const jsonData = JSON.parse(fileContent);
        
        // Call API
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(jsonData)
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const result = await response.json();
        
        // Hide loading
        document.getElementById('loadingOverlay').classList.remove('show');
        
        // Show results
        displayResults(result);
        
    } catch (error) {
        document.getElementById('loadingOverlay').classList.remove('show');
        showToast(`Error: ${error.message}`, 'error');
    }
}

// Display results
function displayResults(result) {
    const isVulnerable = result.prediction === 1;
    const confidence = (result.confidence * 100).toFixed(1);
    const vulnProb = (result.probabilities.vulnerable * 100).toFixed(1);
    
    // Show threshold used
    const thresholdUsed = result.threshold_used || 0.5;
    
    // Show results section
    document.getElementById('resultsSection').style.display = 'block';
    document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth' });
    
    // Set badge
    const badge = document.getElementById('resultBadge');
    badge.className = `result-badge ${isVulnerable ? 'vulnerable' : 'safe'}`;
    badge.textContent = isVulnerable ? '⚠️ VULNERABLE' : '✅ SAFE';
    
    // Set icon
    const icon = document.getElementById('resultIcon');
    icon.className = `result-icon ${isVulnerable ? 'vulnerable' : 'safe'}`;
    icon.innerHTML = isVulnerable ? '<i class="fas fa-exclamation-triangle"></i>' : '<i class="fas fa-check"></i>';
    
    // Set label
    const label = document.getElementById('predictionLabel');
    label.textContent = isVulnerable ? 'SQL Injection Detected!' : 'Code is Safe';
    label.style.color = isVulnerable ? 'var(--vulnerable)' : 'var(--safe)';
    
    // Set confidence bar
    const confidenceFill = document.getElementById('confidenceFill');
    confidenceFill.className = `confidence-fill ${isVulnerable ? 'vulnerable' : 'safe'}`;
    confidenceFill.style.width = confidence + '%';
    confidenceFill.textContent = confidence + '%';
    
    document.getElementById('confidenceText').textContent = confidence + '%';
    
    // Set probabilities
    document.getElementById('probSafe').textContent = (result.probabilities.safe * 100).toFixed(1) + '%';
    document.getElementById('probVuln').textContent = (result.probabilities.vulnerable * 100).toFixed(1) + '%';
    
    // Set metrics
    document.getElementById('codeLength').textContent = result.code_length.toLocaleString();
    document.getElementById('dfgNodes').textContent = result.dfg_nodes;
    document.getElementById('dfgEdges').textContent = result.dfg_edges;
    document.getElementById('inferenceTime').textContent = result.inference_time_ms;
    
    // Add threshold info to metrics
    const metricsHtml = `
        <div class="metric-card">
            <i class="fas fa-sliders-h"></i>
            <div>
                <strong>${(thresholdUsed * 100).toFixed(0)}%</strong>
                <span>Threshold</span>
            </div>
        </div>
    `;
    
    // Insert after inference time
    document.getElementById('inferenceTime').parentElement.parentElement.insertAdjacentHTML('beforeend', metricsHtml);
    
    // Better interpretation
    const recommendations = document.getElementById('recommendations');
    if (isVulnerable) {
        recommendations.innerHTML = `
            <h4><i class="fas fa-shield-alt"></i> Security Recommendations</h4>
            <ul>
                <li>Use parameterized queries (PreparedStatement) instead of string concatenation</li>
                <li>Validate and sanitize all user inputs</li>
                <li>Implement input whitelisting for expected data patterns</li>
                <li>Use ORM frameworks with built-in SQL injection protection</li>
                <li>Apply principle of least privilege for database accounts</li>
                <li>Enable SQL query logging and monitoring</li>
            </ul>
        `;
        recommendations.style.display = 'block';
        
        showToast('⚠️ SQL Injection vulnerability detected!', 'error');
        
        if (vulnProb < 60) {
            recommendations.innerHTML += `
                <p style="color: #92400e; margin-top: 10px;">
                    ⚠️ <strong>Note:</strong> Low confidence (${vulnProb}%). Manual review recommended.
                </p>
            `;
        }
    } else {
        recommendations.style.display = 'none';
        showToast('✅ No vulnerabilities detected!', 'success');
        
        if (vulnProb > 40 && vulnProb < 60) {
            recommendations.innerHTML = `
                <h4><i class="fas fa-info-circle"></i> Analysis</h4>
                <p style="color: #92400e;">
                    The prediction is close to threshold (${vulnProb}% vulnerable). 
                    Consider additional security review.
                </p>
            `;
            recommendations.style.background = '#fef3c7';
            recommendations.style.display = 'block';
        }
    }
}

// Show toast notification
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icon = type === 'success' ? 'fa-check-circle' : 
                 type === 'error' ? 'fa-times-circle' : 
                 type === 'warning' ? 'fa-exclamation-triangle' : 
                 'fa-info-circle';
    
    toast.innerHTML = `
        <i class="fas ${icon}"></i>
        <span>${message}</span>
    `;
    
    container.appendChild(toast);
    
    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}

// Utility functions
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

function showAbout() {
    alert(`SQL Injection Detector v1.0
    
Powered by GraphCodeBERT AI model trained on vulnerability datasets.

Features:
- Real-time SQL injection detection
- Graph Neural Network analysis
- High accuracy prediction
- Fast inference (< 100ms)

Technology Stack:
- GraphCodeBERT (Microsoft Research)
- PyTorch + PyTorch Geometric
- Flask API Server
- Modern Web Interface`);
}

function showHelp() {
    alert(`How to Use:

1. Make sure the model server is running:
   python model_server.py --preload

2. Upload a JSON file containing CPG data
   (Generated by Joern analysis tool)

3. Click "Analyze Code" button

4. Review the prediction results and recommendations

For more information, visit the documentation.`);
}
