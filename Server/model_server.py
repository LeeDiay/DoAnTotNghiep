"""
GraphCodeBERT Model Server - Fast Inference API
Load model once, reuse for multiple predictions
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS  # NEW: Enable CORS
from transformers import RobertaTokenizer, RobertaModel, RobertaConfig
from torch_geometric.nn import GATConv
import torch.nn as nn
from datetime import datetime

import warnings
warnings.filterwarnings('ignore', message='Some weights of RobertaModel')

# Import model architecture
import sys
sys.path.append(os.path.dirname(__file__))

# Try to import from train_simple_v2 first, fallback to test script
try:
    from train_simple_v2 import SimpleSQLInjectionDetector
    USE_SIMPLE_MODEL = True
    print("[+] Using SimpleSQLInjectionDetector")
except ImportError:
    from test_graphcodebert_sqli import GraphCodeBERTClassifier
    USE_SIMPLE_MODEL = False
    print("[+] Using GraphCodeBERTClassifier")

# Always need parser
from test_graphcodebert_sqli import CPGParser

import tempfile
from pathlib import Path

# Import pipeline functions - UPDATED to use Windows version
from pipeline_done_for_window import create_bin_from_java, create_json_from_bin, remove_java_comments

# ============================================================================
# GLOBAL MODEL CACHE
# ============================================================================

class ModelCache:
    """Singleton model cache - load once, reuse forever"""
    
    _instance = None
    _models = {}  # Dictionary to store multiple models by scan_type
    _devices = {}
    _parsers = {}
    _model_paths = {}
    _optimal_thresholds = {}
    _model_types = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelCache, cls).__new__(cls)
        return cls._instance
    
    def load_model(self, scan_type, model_path):
        """Load model for specific scan type and cache it"""
        if scan_type in self._models and self._model_paths.get(scan_type) == model_path:
            print(f"✅ Model for {scan_type} already loaded in cache!")
            return self._models[scan_type], self._devices[scan_type], self._parsers[scan_type]
        
        print(f"🔄 Loading model for {scan_type} from: {model_path}")
        start_time = datetime.now()
        
        # Device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load checkpoint first to determine model type
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=device)
        
        # Determine model architecture based on checkpoint
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Check if simple model (no graph layers)
        has_graph_layers = any('graph' in key for key in state_dict.keys())
        
        # Initialize correct model
        if has_graph_layers:
            print("    Detected: GraphCodeBERT with Graph layers")
            model = GraphCodeBERTClassifier(num_labels=2, dropout=0.3)
            model_type = 'advanced'
        else:
            print("    Detected: Simple SQL Injection Detector")
            model = SimpleSQLInjectionDetector(num_labels=2)
            model_type = 'simple'
        
        # Load weights
        optimal_threshold = 0.7
        try:
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"    Epoch: {checkpoint.get('epoch', 'unknown')}")
                print(f"    Best F1: {checkpoint.get('best_f1', checkpoint.get('best_val_f1', 0)):.4f}")
                
                if 'optimal_threshold' in checkpoint:
                    optimal_threshold = checkpoint['optimal_threshold']
                    print(f"    Optimal Threshold: {optimal_threshold:.2f}")
                else:
                    print(f"    Using default threshold: 0.5")
            else:
                model.load_state_dict(checkpoint)
                print(f"    Using default threshold: 0.5")
        except Exception as e:
            print(f"    ⚠️  Error loading weights: {e}")
            print(f"    Attempting partial load...")
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"    Loaded {len(pretrained_dict)}/{len(model_dict)} layers")
        
        model = model.to(device)
        model.eval()
        
        # Initialize parser
        parser = CPGParser(max_length=512)
        
        # Cache model
        self._models[scan_type] = model
        self._devices[scan_type] = device
        self._parsers[scan_type] = parser
        self._model_paths[scan_type] = model_path
        self._optimal_thresholds[scan_type] = optimal_threshold
        self._model_types[scan_type] = model_type
        
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"✅ Model for {scan_type} loaded in {elapsed:.2f}s and cached in memory!")
        
        return model, device, parser
    
    def get_model(self, scan_type):
        """Get cached model for scan type"""
        if scan_type not in self._models:
            return None, None, None, None, None
        return (
            self._models[scan_type],
            self._devices[scan_type],
            self._parsers[scan_type],
            self._optimal_thresholds[scan_type],
            self._model_types[scan_type]
        )
    
    def predict(self, scan_type, json_file_or_data, threshold=None):
        """Fast prediction using cached model for specific scan type"""
        model, device, parser, optimal_threshold, model_type = self.get_model(scan_type)
        
        if model is None:
            raise RuntimeError(f"Model for {scan_type} not loaded! Call load_model() first")
        
        if threshold is None:
            threshold = optimal_threshold
        
        # Load JSON data
        if isinstance(json_file_or_data, str):
            with open(json_file_or_data, 'r', encoding='utf-8') as f:
                cpg_data = json.load(f)
        else:
            cpg_data = json_file_or_data
        
        # Parse CPG
        code = parser.extract_code_from_cpg(cpg_data)
        dfg_edges, node_map = parser.extract_dfg_from_cpg(cpg_data)
        
        if not code:
            return None
        
        # Tokenize
        features = parser.tokenize_and_encode(code, dfg_edges)
        
        # Prepare batch
        input_ids = features['input_ids'].unsqueeze(0).to(device)
        attention_mask = features['attention_mask'].unsqueeze(0).to(device)
        
        # Predict based on model type
        with torch.no_grad():
            if model_type == 'simple':
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            else:
                position_idx = features['position_idx'].unsqueeze(0).to(device)
                dfg_matrix = features['dfg_matrix'].unsqueeze(0).to(device)
                edge_index = [features['edge_index'].to(device)]
                
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_idx=position_idx,
                    dfg_matrix=dfg_matrix,
                    edge_index=edge_index
                )
            
            probs = F.softmax(logits, dim=1)
            vuln_prob = probs[0, 1].item()
            pred_class = 1 if vuln_prob >= threshold else 0
            confidence = probs[0, pred_class].item()
        
        return {
            'prediction': pred_class,
            'label': "VULNERABLE" if pred_class == 1 else "SAFE",
            'confidence': float(confidence),
            'probabilities': {
                'safe': float(probs[0, 0].item()),
                'vulnerable': float(probs[0, 1].item())
            },
            'threshold_used': float(threshold),
            'model_type': model_type,
            'code_length': len(code),
            'dfg_edges': len(dfg_edges),
            'dfg_nodes': len(node_map)
        }


# ============================================================================
# CPG GENERATION FROM RAW CODE
# ============================================================================

def generate_cpg_from_code(code_string, script_template="graph-for-funcs6.sc", clean_comments=True):
    """
    Generate CPG JSON from raw code string using pipeline
    Returns: (success, cpg_data_dict, error_msg)
    """
    temp_dir = Path(tempfile.mkdtemp(prefix="vuldetect_"))
    
    try:
        print(f"[Pipeline] Creating temp dir: {temp_dir}")
        
        # Step 0: Clean code (remove comments if requested)
        if clean_comments:
            print(f"[Pipeline] Step 0: Cleaning code (removing comments)...")
            cleaned_code = remove_java_comments(code_string)
            
            if not cleaned_code:
                return False, None, "Code is empty after removing comments"
            
            original_lines = len(code_string.split('\n'))
            cleaned_lines = len(cleaned_code.split('\n'))
            print(f"[Pipeline] Cleaned: {original_lines} lines → {cleaned_lines} lines")
            code_string = cleaned_code
        
        # Step 1: Create BIN from Java code
        print(f"[Pipeline] Step 1: Creating BIN from code...")
        success_bin, bin_path, error_bin = create_bin_from_java(code_string, temp_dir)
        
        if not success_bin:
            return False, None, f"Failed to create BIN: {error_bin}"
        
        print(f"[Pipeline] ✅ BIN created: {bin_path}")
        
        # Step 2: Create JSON from BIN
        print(f"[Pipeline] Step 2: Creating JSON from BIN...")
        success_json, json_content, error_json = create_json_from_bin(
            bin_path, script_template, temp_dir
        )
        
        if not success_json:
            return False, None, f"Failed to create JSON: {error_json}"
        
        print(f"[Pipeline] ✅ JSON content generated")
        
        # Step 3: Parse JSON (remove first line if present)
        print(f"[Pipeline] Step 3: Parsing JSON...")
        lines = json_content.splitlines()
        if lines:
            # Remove first line (usually joern output header)
            json_str = '\n'.join(lines[1:]) if len(lines) > 1 else lines[0]
        else:
            json_str = '{}'
        
        cpg_data = json.loads(json_str)
        print(f"[Pipeline] ✅ CPG data parsed successfully")
        
        return True, cpg_data, None
        
    except json.JSONDecodeError as e:
        return False, None, f"Failed to parse JSON: {str(e)}"
    except Exception as e:
        import traceback
        traceback.print_exc()
        return False, None, f"Pipeline error: {str(e)}"
    finally:
        # Cleanup temp directory
        import shutil
        try:
            shutil.rmtree(temp_dir)
            print(f"[Pipeline] Cleaned up temp dir: {temp_dir}")
        except Exception as e:
            print(f"[Pipeline] Warning: Failed to cleanup {temp_dir}: {e}")

# ============================================================================
# FLASK API
# ============================================================================

app = Flask(__name__, 
            template_folder='templates',  # NEW
            static_folder='static')       # NEW
CORS(app)  # NEW: Enable CORS for API

model_cache = ModelCache()

# Model paths for each vulnerability type
MODEL_PATHS = {
    'sql_injection': os.environ.get('SQL_MODEL_PATH', './model_sqli.pt'),
    'path_traversal': os.environ.get('PATH_MODEL_PATH', './model_path_traversal.pt'),
    'command_injection': os.environ.get('CMD_MODEL_PATH', './model_cmdi.pt'),
}

# NEW: Web UI Route
@app.route('/')
def index():
    """Serve web UI"""
    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    loaded_models = {}
    for scan_type in MODEL_PATHS.keys():
        model, device, parser, threshold, model_type = model_cache.get_model(scan_type)
        loaded_models[scan_type] = {
            'loaded': model is not None,
            'model_path': model_cache._model_paths.get(scan_type),
            'model_type': model_type,
            'device': str(device) if device else None,
            'optimal_threshold': threshold
        }
    
    return jsonify({
        'status': 'ok',
        'models': loaded_models
    })

@app.route('/load', methods=['POST'])
def load_model():
    """Load model endpoint"""
    data = request.json
    scan_type = data.get('scan_type', 'sql_injection')
    model_path = data.get('model_path', MODEL_PATHS.get(scan_type))
    
    if not model_path:
        return jsonify({
            'status': 'error',
            'message': f'No model path configured for {scan_type}'
        }), 400
    
    try:
        model_cache.load_model(scan_type, model_path)
        return jsonify({
            'status': 'success',
            'message': f'Model for {scan_type} loaded and cached',
            'model_path': model_path,
            'scan_type': scan_type
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Predict endpoint - compatible with VulDetect extension"""
    start_time = datetime.now()
    
    scan_type = 'sql_injection'  # default
    cpg_elapsed = 0
    
    # Get input from VulDetect extension
    if request.json:
        if 'code' in request.json and 'scan_type' in request.json:
            raw_code = request.json.get('code', '')
            scan_type = request.json.get('scan_type', 'sql_injection')
            clean_comments = request.json.get('clean_comments', True)
            
            if not raw_code:
                return jsonify({
                    'status': 'error',
                    'vulnerability': 'Unknown',
                    'confidence': 0.0,
                    'detail': 'No code provided for scanning'
                }), 400
            
            # Generate CPG from raw code
            print(f"\n[API] Generating CPG from raw code ({len(raw_code)} chars)...")
            cpg_start = datetime.now()
            
            success, cpg_data, error = generate_cpg_from_code(raw_code, clean_comments=clean_comments)
            
            cpg_elapsed = (datetime.now() - cpg_start).total_seconds()
            
            if not success:
                print(f"[API] ❌ CPG generation failed: {error}")
                return jsonify({
                    'status': 'error',
                    'vulnerability': 'Error',
                    'confidence': 0.0,
                    'detail': f'Failed to parse code: {error}',
                    'cpg_time_ms': int(cpg_elapsed * 1000)
                }), 400
            
            print(f"[API] ✅ CPG generated in {cpg_elapsed:.2f}s")
            
        elif 'file_path' in request.json:
            file_path = request.json['file_path']
            with open(file_path, 'r', encoding='utf-8') as f:
                cpg_data = json.load(f)
            scan_type = request.json.get('scan_type', 'sql_injection')
        else:
            cpg_data = request.json
            scan_type = request.json.get('scan_type', 'sql_injection')
            
    elif 'file' in request.files:
        file = request.files['file']
        cpg_data = json.load(file)
        scan_type = request.form.get('scan_type', 'sql_injection')
    else:
        return jsonify({
            'status': 'error',
            'vulnerability': 'Unknown',
            'confidence': 0.0,
            'detail': 'No input provided'
        }), 400
    
    # Get custom threshold if provided
    custom_threshold = None
    if request.json and 'threshold' in request.json:
        custom_threshold = float(request.json['threshold'])
    
    # Handle "all" scan type - run through all 4 models
    if scan_type == 'all':
        print(f"\n[API] Running scan on ALL vulnerability types...")
        
        all_results = []
        all_scan_types = ['sql_injection', 'path_traversal', 'command_injection']
        
        for vuln_type in all_scan_types:
            # Load model if not already loaded
            model, device, parser, threshold, model_type = model_cache.get_model(vuln_type)
            if model is None:
                model_path = MODEL_PATHS.get(vuln_type)
                if model_path and os.path.exists(model_path):
                    print(f"[API] Loading model for {vuln_type}...")
                    try:
                        model_cache.load_model(vuln_type, model_path)
                    except Exception as e:
                        print(f"[API] ⚠️  Failed to load model for {vuln_type}: {e}")
                        continue
                else:
                    print(f"[API] ⚠️  Model not found for {vuln_type}")
                    continue
            
            # Predict
            try:
                result = model_cache.predict(vuln_type, cpg_data, threshold=custom_threshold)
                if result:
                    result['scan_type'] = vuln_type
                    all_results.append(result)
            except Exception as e:
                print(f"[API] ⚠️  Prediction failed for {vuln_type}: {e}")
                continue
        
        if not all_results:
            return jsonify({
                'status': 'error',
                'vulnerability': 'Error',
                'confidence': 0.0,
                'detail': 'No models available or all predictions failed'
            }), 500
        
        # Aggregate results - find highest vulnerability probability
        vulnerable_results = [r for r in all_results if r['prediction'] == 1]
        
        if vulnerable_results:
            # Sort by confidence (descending)
            vulnerable_results.sort(key=lambda x: x['confidence'], reverse=True)
            primary_result = vulnerable_results[0]
            
            # Count vulnerabilities found
            vuln_count = len(vulnerable_results)
            vuln_types = [r['scan_type'] for r in vulnerable_results]
            
            vulnerability_map = {
                'sql_injection': 'SQL Injection',
                'path_traversal': 'Path Traversal',
                'command_injection': 'Command Injection'
            }
            
            vuln_names = [vulnerability_map.get(vt, vt) for vt in vuln_types]
            
            detail = f'Multiple vulnerabilities detected ({vuln_count} found): {", ".join(vuln_names)}. '
            detail += f'Highest confidence: {vulnerability_map.get(primary_result["scan_type"], "Unknown")} '
            detail += f'({primary_result["confidence"]*100:.1f}% confidence).'
            
            response = {
                'status': 'success',
                'vulnerability': 'Multiple Vulnerabilities',
                'confidence': float(primary_result['confidence']),
                'detail': detail,
                '_raw': {
                    'all_results': all_results,
                    'vulnerable_count': vuln_count,
                    'primary_vulnerability': primary_result['scan_type'],
                    'label': 'VULNERABLE'
                }
            }
        else:
            # All models predict safe
            avg_confidence = sum(r['confidence'] for r in all_results) / len(all_results)
            
            detail = f'No significant vulnerabilities detected across all scan types. '
            detail += f'Code appears to follow secure coding practices (average {avg_confidence*100:.1f}% confidence).'
            
            response = {
                'status': 'success',
                'vulnerability': 'All Vulnerabilities',
                'confidence': float(avg_confidence),
                'detail': detail,
                '_raw': {
                    'all_results': all_results,
                    'vulnerable_count': 0,
                    'label': 'SAFE'
                }
            }
        
        # Add timing
        elapsed = (datetime.now() - start_time).total_seconds()
        response['_raw']['inference_time_ms'] = int((elapsed - cpg_elapsed) * 1000)
        response['_raw']['total_time_ms'] = int(elapsed * 1000)
        if cpg_elapsed > 0:
            response['_raw']['cpg_time_ms'] = int(cpg_elapsed * 1000)
        
        return jsonify(response)
    
    # Single scan type prediction
    # Load model if not already loaded
    model, device, parser, threshold, model_type = model_cache.get_model(scan_type)
    if model is None:
        model_path = MODEL_PATHS.get(scan_type)
        if not model_path or not os.path.exists(model_path):
            return jsonify({
                'status': 'error',
                'vulnerability': 'Error',
                'confidence': 0.0,
                'detail': f'Model not found for {scan_type}'
            }), 500
        
        try:
            model_cache.load_model(scan_type, model_path)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'vulnerability': 'Error',
                'confidence': 0.0,
                'detail': f'Failed to load model: {str(e)}'
            }), 500
    
    # Predict
    try:
        result = model_cache.predict(scan_type, cpg_data, threshold=custom_threshold)
        
        if result is None:
            return jsonify({
                'status': 'error',
                'vulnerability': 'Unknown',
                'confidence': 0.0,
                'detail': 'No code found in CPG or failed to parse'
            }), 400
        
        # Add timing
        elapsed = (datetime.now() - start_time).total_seconds()
        result['inference_time_ms'] = int((elapsed - cpg_elapsed) * 1000)
        result['total_time_ms'] = int(elapsed * 1000)
        if cpg_elapsed > 0:
            result['cpg_time_ms'] = int(cpg_elapsed * 1000)
        result['status'] = 'success'
        
        # Transform to VulDetect extension format
        vulnerability_map = {
            'sql_injection': 'SQL Injection',
            'path_traversal': 'Path Traversal',
            'command_injection': 'Command Injection'
        }
        
        vulnerability_name = vulnerability_map.get(scan_type, 'Unknown Vulnerability')
        
        # Generate detail message
        if result['prediction'] == 1:  # Vulnerable
            detail_messages = {
                'sql_injection': 'Potential SQL injection detected. User input may be concatenated directly into SQL query without proper sanitization or parameterization.',
                'path_traversal': 'Potential path traversal detected. File paths may be constructed using user input without proper validation.',
                'command_injection': 'Potential command injection detected. System commands may be executed with user-controlled input.'
            }
            detail = detail_messages.get(scan_type, f'Vulnerability detected in code with {result["confidence"]*100:.1f}% confidence.')
        else:  # Safe
            detail = f'No significant {vulnerability_name.lower()} vulnerability detected. Code appears to follow secure coding practices ({result["confidence"]*100:.1f}% confidence).'
        
        # Return extension-compatible format
        response = {
            'status': 'success',
            'vulnerability': vulnerability_name,
            'confidence': float(result['confidence']),
            'detail': detail,
            '_raw': result
        }
        
        return jsonify(response)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'vulnerability': 'Error',
            'confidence': 0.0,
            'detail': f'Prediction error: {str(e)}'
        }), 500


def main():
    import argparse
    parser = argparse.ArgumentParser(description='GraphCodeBERT Model Server - Multi-Vulnerability Detection')
    parser.add_argument('--sql-model', type=str, default=MODEL_PATHS['sql_injection'],
                       help='Path to SQL injection model')
    parser.add_argument('--path-model', type=str, default=MODEL_PATHS['path_traversal'],
                       help='Path to path traversal model')
    parser.add_argument('--cmd-model', type=str, default=MODEL_PATHS['command_injection'],
                       help='Path to command injection model')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to bind')
    
    args = parser.parse_args()
    
    # Update model paths from arguments
    MODEL_PATHS['sql_injection'] = args.sql_model
    MODEL_PATHS['path_traversal'] = args.path_model
    MODEL_PATHS['command_injection'] = args.cmd_model
    
    print("\n" + "="*80)
    print("GRAPHCODEBERT MODEL SERVER - MULTI-VULNERABILITY DETECTION")
    print("="*80)
    
    # Show configured models
    print("\n[+] Configured Models:")
    for scan_type, model_path in MODEL_PATHS.items():
        exists = "✅" if os.path.exists(model_path) else "❌"
        print(f"    {exists} {scan_type}: {model_path}")
    
    # ALWAYS preload all models before starting server
    print(f"\n[+] Preloading all models (required for startup)...")
    loaded_count = 0
    failed_models = []
    
    for scan_type, model_path in MODEL_PATHS.items():
        if os.path.exists(model_path):
            try:
                print(f"\n[+] Loading {scan_type} model...")
                model_cache.load_model(scan_type, model_path)
                loaded_count += 1
            except Exception as e:
                print(f"[!] Failed to load {scan_type}: {e}")
                failed_models.append(scan_type)
        else:
            print(f"[!] Model file not found for {scan_type}: {model_path}")
            failed_models.append(scan_type)
    
    print(f"\n[+] Loaded {loaded_count}/{len(MODEL_PATHS)} models successfully")
    
    if failed_models:
        print(f"[!] Failed to load models: {', '.join(failed_models)}")
        print(f"[!] Server will start but these scan types will not be available")
    
    if loaded_count == 0:
        print("\n[ERROR] No models loaded! Server cannot start.")
        print("Please check model paths and ensure at least one model file exists.")
        return
    
    print(f"\n[+] Server starting on http://{args.host}:{args.port}")
    print(f"\n[+] Web UI available at: http://localhost:{args.port}")
    print("\nAPI Endpoints:")
    print(f"  GET  /               - Web UI")
    print(f"  GET  /health         - Health check")
    print(f"  POST /predict        - Single prediction (supports 'all' scan type)")
    print(f"  POST /batch_predict  - Batch prediction")
    print(f"  POST /load           - Load specific model")
    print("\nSupported Scan Types:")
    print(f"  - sql_injection")
    print(f"  - path_traversal")
    print(f"  - command_injection")
    print(f"  - all (runs through all loaded models)")
    print("\n" + "="*80 + "\n")
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
