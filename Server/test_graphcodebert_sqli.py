"""
GraphCodeBERT SQL Injection Detection - Testing Script
Test model trên single file JSON (CPG format)
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import RobertaTokenizer, RobertaModel, RobertaConfig
from torch_geometric.nn import GATConv
import argparse
from datetime import datetime

# ============================================================================
# MODEL ARCHITECTURE (Must match training)
# ============================================================================

class SQLInjectionFeatureExtractor(nn.Module):
    """Extract SQL Injection specific features from code"""
    def __init__(self, hidden_size=768):
        super(SQLInjectionFeatureExtractor, self).__init__()
        self.sql_keyword_embedding = nn.Embedding(50, 64)
        self.pattern_conv1 = nn.Conv1d(hidden_size, 256, kernel_size=3, padding=1)
        self.pattern_conv2 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.pattern_pool = nn.AdaptiveMaxPool1d(1)
        self.feature_fusion = nn.Sequential(
            nn.Linear(128 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, hidden_size)
        )
    
    def forward(self, sequence_output, attention_mask):
        batch_size, seq_len, hidden_size = sequence_output.shape
        x = sequence_output.transpose(1, 2)
        x = F.relu(self.pattern_conv1(x))
        x = F.relu(self.pattern_conv2(x))
        pattern_features = self.pattern_pool(x).squeeze(-1)
        keyword_indices = torch.randint(0, 50, (batch_size, 1), device=sequence_output.device)
        keyword_features = self.sql_keyword_embedding(keyword_indices).squeeze(1)
        combined = torch.cat([pattern_features, keyword_features], dim=-1)
        sql_features = self.feature_fusion(combined)
        return sql_features


class GraphAttentionLayer(nn.Module):
    """Multi-head Graph Attention for DFG processing"""
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(GraphAttentionLayer, self).__init__()
        self.gat1 = GATConv(hidden_size, hidden_size // num_heads, heads=num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_size, hidden_size // num_heads, heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, edge_index):
        identity = x
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.norm1(x + identity)
        identity = x
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.norm2(x + identity)
        return x


class GraphCodeBERTClassifier(nn.Module):
    """Enhanced GraphCodeBERT model for SQL Injection detection"""
    
    def __init__(self, model_name='microsoft/graphcodebert-base', num_labels=2, dropout=0.3):
        super(GraphCodeBERTClassifier, self).__init__()
        
        self.config = RobertaConfig.from_pretrained(model_name)
        self.encoder = RobertaModel.from_pretrained(model_name)
        
        hidden_size = self.config.hidden_size
        
        self.sqli_feature_extractor = SQLInjectionFeatureExtractor(hidden_size)
        self.graph_attention_layer = GraphAttentionLayer(hidden_size, num_heads=8, dropout=dropout)
        
        self.sequence_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=12,
            dropout=dropout,
            batch_first=True
        )
        
        self.bilstm = nn.LSTM(
            hidden_size, 
            hidden_size // 2, 
            num_layers=2,
            bidirectional=True,
            dropout=dropout,
            batch_first=True
        )
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout * 1.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout * 1.5),
            nn.Linear(128, num_labels)
        )
        
        self.graph_attention_pool = nn.Linear(hidden_size, 1)
        self.use_graph = True
        self.residual_proj1 = nn.Linear(hidden_size, num_labels)
        self.residual_proj2 = nn.Linear(hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask, position_idx=None, dfg_matrix=None, edge_index=None):
        batch_size = input_ids.size(0)
        
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        cls_output = sequence_output[:, 0, :]
        
        sqli_features = self.sqli_feature_extractor(sequence_output, attention_mask)
        
        attended_output, _ = self.sequence_attention(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=~attention_mask.bool()
        )
        attended_cls = attended_output[:, 0, :]
        
        lstm_output, _ = self.bilstm(sequence_output)
        lstm_cls = lstm_output[:, 0, :]
        
        graph_features_list = []
        if self.use_graph and edge_index is not None:
            for i in range(batch_size):
                if edge_index[i].numel() > 0 and edge_index[i].size(1) > 0:
                    node_features = sequence_output[i]
                    graph_out = self.graph_attention_layer(node_features, edge_index[i])
                    attention_weights = torch.softmax(self.graph_attention_pool(graph_out), dim=0)
                    pooled_graph = (graph_out * attention_weights).sum(dim=0)
                    graph_features_list.append(pooled_graph)
                else:
                    graph_features_list.append(torch.zeros(self.config.hidden_size, device=input_ids.device))
            graph_features = torch.stack(graph_features_list)
        else:
            graph_features = torch.zeros_like(cls_output)
        
        combined_features = torch.cat([
            cls_output + attended_cls + lstm_cls,
            graph_features,
            sqli_features
        ], dim=-1)
        
        fused_features = self.feature_fusion(combined_features)
        logits = self.classifier(fused_features)
        
        residual1 = self.residual_proj1(cls_output)
        residual2 = self.residual_proj2(graph_features)
        final_logits = logits + 0.2 * residual1 + 0.15 * residual2
        
        return final_logits


# ============================================================================
# JSON CPG PARSER
# ============================================================================

class CPGParser:
    """Parse CPG từ JSON file và extract code features"""
    
    def __init__(self, max_length=512):
        self.max_length = max_length
        self.tokenizer = RobertaTokenizer.from_pretrained('microsoft/graphcodebert-base')
    
    def extract_code_from_cpg(self, cpg_data):
        """Extract source code từ CPG JSON"""
        code_lines = []
        
        if 'functions' not in cpg_data:
            return ""
        
        for func in cpg_data['functions']:
            if 'AST' not in func:
                continue
            
            # Extract code từ AST nodes
            for node in func['AST']:
                if 'properties' in node and 'CODE' in node['properties']:
                    code = node['properties']['CODE']
                    if code and code not in ['RET', 'this']:
                        code_lines.append(code)
        
        return " ".join(code_lines)
    
    def extract_dfg_from_cpg(self, cpg_data):
        """Extract Data Flow Graph từ CPG"""
        edges = []
        node_map = {}
        
        if 'functions' not in cpg_data:
            return edges, node_map
        
        for func in cpg_data['functions']:
            if 'PDG' not in func:
                continue
            
            # Build node map
            for node in func['PDG']:
                node_id = node['id']
                node_map[node_id] = len(node_map)
            
            # Extract edges
            for node in func['PDG']:
                if 'edges' not in node:
                    continue
                
                src_id = node['id']
                for edge in node['edges']:
                    if edge['edgeType'] == 'REACHING_DEF':
                        dst_id = edge['in']
                        if src_id in node_map and dst_id in node_map:
                            edges.append([node_map[src_id], node_map[dst_id]])
        
        return edges, node_map
    
    def tokenize_and_encode(self, code, dfg_edges, max_nodes=512):
        """Tokenize code và tạo features"""
        
        # Tokenize code
        tokens = self.tokenizer.tokenize(code)[:self.max_length-2]
        tokens = [self.tokenizer.cls_token] + tokens + [self.tokenizer.sep_token]
        
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        attention_mask = [1] * len(input_ids)
        
        # Padding
        padding_length = self.max_length - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * padding_length
        attention_mask += [0] * padding_length
        
        # Position indices
        position_idx = list(range(self.max_length))
        
        # DFG matrix
        num_nodes = min(len(input_ids), max_nodes)
        dfg_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        
        for edge in dfg_edges:
            src, dst = edge
            if src < num_nodes and dst < num_nodes:
                dfg_matrix[src, dst] = 1.0
        
        # Edge index for GNN
        if len(dfg_edges) > 0:
            edge_index = np.array(dfg_edges, dtype=np.int64).T
            # Filter edges within bounds
            valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
            edge_index = edge_index[:, valid_mask]
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'position_idx': torch.tensor(position_idx, dtype=torch.long),
            'dfg_matrix': torch.tensor(dfg_matrix, dtype=torch.float32),
            'edge_index': torch.tensor(edge_index, dtype=torch.long)
        }


# ============================================================================
# PREDICTION
# ============================================================================

def load_model(model_path, device):
    """Load trained model"""
    print(f"[+] Loading model from: {model_path}")
    
    model = GraphCodeBERTClassifier(num_labels=2, dropout=0.3)
    
    # Fix: Add weights_only=False for PyTorch 2.6+ compatibility
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Fallback for older PyTorch versions
        checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"    Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        if 'best_val_f1' in checkpoint:
            print(f"    Best validation F1: {checkpoint['best_val_f1']:.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    print("    ✅ Model loaded successfully!")
    return model


def predict_single_file(model, json_file, device):
    """Predict vulnerability for a single JSON file"""
    
    print(f"\n[+] Processing file: {json_file}")
    
    # Load JSON
    with open(json_file, 'r', encoding='utf-8') as f:
        cpg_data = json.load(f)
    
    # Parse CPG
    parser = CPGParser(max_length=512)
    code = parser.extract_code_from_cpg(cpg_data)
    dfg_edges, node_map = parser.extract_dfg_from_cpg(cpg_data)
    
    print(f"    Code extracted: {len(code)} characters")
    print(f"    DFG edges: {len(dfg_edges)}")
    print(f"    DFG nodes: {len(node_map)}")
    
    if not code:
        print("    ⚠️  No code found in JSON!")
        return None
    
    # Tokenize and encode
    features = parser.tokenize_and_encode(code, dfg_edges)
    
    # Add batch dimension
    input_ids = features['input_ids'].unsqueeze(0).to(device)
    attention_mask = features['attention_mask'].unsqueeze(0).to(device)
    position_idx = features['position_idx'].unsqueeze(0).to(device)
    dfg_matrix = features['dfg_matrix'].unsqueeze(0).to(device)
    edge_index = [features['edge_index'].to(device)]
    
    # Predict
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_idx=position_idx,
            dfg_matrix=dfg_matrix,
            edge_index=edge_index
        )
        
        probs = F.softmax(logits, dim=1)
        pred_class = torch.argmax(logits, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    # Results
    label = "🔴 VULNERABLE (SQL Injection)" if pred_class == 1 else "✅ SAFE"
    
    print(f"\n{'='*80}")
    print(f"PREDICTION RESULTS")
    print(f"{'='*80}")
    print(f"File: {os.path.basename(json_file)}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"\nProbabilities:")
    print(f"  Safe:       {probs[0, 0].item():.2%}")
    print(f"  Vulnerable: {probs[0, 1].item():.2%}")
    print(f"{'='*80}\n")
    
    # Show code snippet
    print(f"Code snippet:")
    print("-" * 80)
    print(code[:500] + ("..." if len(code) > 500 else ""))
    print("-" * 80)
    
    return {
        'file': json_file,
        'prediction': pred_class,
        'label': label,
        'confidence': confidence,
        'probabilities': {
            'safe': probs[0, 0].item(),
            'vulnerable': probs[0, 1].item()
        },
        'code': code
    }


def main():
    parser = argparse.ArgumentParser(description='Test GraphCodeBERT SQL Injection Detection')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (.pt file)')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input JSON file (CPG format)')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save prediction results (JSON)')
    
    args = parser.parse_args()
    
    # Check files
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        return
    
    if not os.path.exists(args.input):
        print(f"❌ Input file not found: {args.input}")
        return
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Using device: {device}")
    
    # Load model
    model = load_model(args.model, device)
    
    # Predict
    result = predict_single_file(model, args.input, device)
    
    if result and args.output:
        # Save results
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"✅ Results saved to: {args.output}")


if __name__ == "__main__":
    main()
