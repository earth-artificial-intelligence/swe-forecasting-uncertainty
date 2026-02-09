
import sys
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neighbors import kneighbors_graph
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List, Optional
import pickle
from pathlib import Path
from datetime import datetime
import warnings
import gc
warnings.filterwarnings('ignore')

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

import lstm_transformer

ModelComparisonConfig = lstm_transformer.ModelComparisonConfig
DataProcessor = lstm_transformer.DataProcessor
ModelTrainer = lstm_transformer.ModelTrainer
ModelEvaluator = lstm_transformer.ModelEvaluator
VisualizationGenerator = lstm_transformer.VisualizationGenerator

from gcn_vs_physics_informed import (
    build_adjacency_matrix,
    PhysicsInformedGCN,
    load_graph_data_from_cache,
    save_graph_data_to_cache
)

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

def quantile_loss(y_true: torch.Tensor, y_pred: torch.Tensor, quantile: float) -> torch.Tensor:
    error = y_true - y_pred
    loss = torch.max(quantile * error, (quantile - 1) * error)
    return torch.mean(loss)

def multi_quantile_loss(y_true: torch.Tensor, y_pred_quantiles: torch.Tensor, 
                        quantiles: List[float]) -> torch.Tensor:
    total_loss = 0.0
    for i, q in enumerate(quantiles):
        total_loss += quantile_loss(y_true, y_pred_quantiles[:, i], q)
    return total_loss / len(quantiles)

class ProbabilisticPhysicsInformedGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3, dropout=0.1,
                 temp_feature_idx=None, precip_feature_idx=None,
                 elevation_feature_idx=None, day_of_year_idx=None,
                 physics_weight=0.02, sequence_length=30,
                 quantiles=[0.1, 0.5, 0.9], n_quantiles=3):
        super(ProbabilisticPhysicsInformedGCN, self).__init__()
        
        self.backbone = PhysicsInformedGCN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            temp_feature_idx=temp_feature_idx,
            precip_feature_idx=precip_feature_idx,
            elevation_feature_idx=elevation_feature_idx,
            day_of_year_idx=day_of_year_idx,
            physics_weight=physics_weight,
            sequence_length=sequence_length
        )
        
        self.quantiles = quantiles if quantiles else [i / (n_quantiles + 1) for i in range(1, n_quantiles + 1)]
        self.n_quantiles = len(self.quantiles)
        
        self.quantile_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            ) for _ in range(self.n_quantiles)
        ])
        
        self.temp_feature_idx = temp_feature_idx
        self.precip_feature_idx = precip_feature_idx
        self.elevation_feature_idx = elevation_feature_idx
        self.day_of_year_idx = day_of_year_idx
        self.physics_weight = physics_weight
        self.sequence_length = sequence_length
        
    def forward(self, x, adj=None):
        if x.dim() == 3 and x.shape[1] == self.backbone.sequence_length:
            batch_size, seq_len, input_dim = x.shape
            lstm_out, (h_n, c_n) = self.backbone.temporal_encoder(x)
            last_hidden = lstm_out[:, -1, :]
            mean_pooled = torch.mean(lstm_out, dim=1)
            temporal_features = (last_hidden + mean_pooled) / 2
            x_flat = self.backbone.temporal_pooling(temporal_features)
            x_flat = self.backbone.input_projection(x_flat)
            
            for graph_layer in self.backbone.graph_layers:
                x_flat = graph_layer(x_flat)
            
            x_last_day = x[:, -1, :]
            physics_features = self.backbone.extract_physics_features(x_last_day.unsqueeze(1))
            physics_embed = self.backbone.physics_embedding(physics_features)
            pooled = x_flat
            
        elif x.dim() == 2:
            x_flat = self.backbone.input_projection(x)
            for graph_layer in self.backbone.graph_layers:
                x_flat = graph_layer(x_flat)
            physics_features = self.backbone.extract_physics_features(x.unsqueeze(1))
            physics_embed = self.backbone.physics_embedding(physics_features)
            pooled = x_flat
        else:
            batch_size, n_nodes, input_dim = x.shape
            x_flat = x.reshape(-1, input_dim)
            x_flat = self.backbone.input_projection(x_flat)
            
            residual = x_flat
            for i, graph_layer in enumerate(self.backbone.graph_layers):
                x_flat = x_flat.reshape(batch_size, n_nodes, self.backbone.hidden_dim)
                x_flat = torch.bmm(adj.unsqueeze(0).expand(batch_size, -1, -1), x_flat)
                x_flat = x_flat.reshape(batch_size * n_nodes, self.backbone.hidden_dim)
                x_flat = graph_layer(x_flat)
                if i > 0:
                    x_flat = x_flat + residual
                residual = x_flat
            
            x_gcn = x_flat.reshape(batch_size, n_nodes, self.backbone.hidden_dim)
            x_att, _ = self.backbone.attention(x_gcn, x_gcn, x_gcn)
            physics_features = self.backbone.extract_physics_features(x)
            physics_embed = self.backbone.physics_embedding(physics_features)
            pooled = torch.mean(x_att, dim=1)
        
        fused = torch.cat([pooled, physics_embed], dim=1)
        physics_constrained = self.backbone.physics_constraint(fused)
        final_fused = torch.cat([pooled, physics_constrained], dim=1)
        backbone_features = self.backbone.feature_fusion(final_fused)
        
        quantile_preds = []
        for head in self.quantile_heads:
            quantile_preds.append(head(backbone_features))
        
        quantile_predictions = torch.cat(quantile_preds, dim=1)
        
        quantile_predictions = quantile_predictions * self.backbone.scale + self.backbone.bias
        
        median_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else self.n_quantiles // 2
        median_pred = quantile_predictions[:, median_idx:median_idx+1]
        
        temp = None
        if self.backbone.temp_feature_idx is not None:
            if x.dim() == 2:
                temp = x[:, self.backbone.temp_feature_idx:self.backbone.temp_feature_idx+1]
            elif x.dim() == 3 and x.shape[1] == self.backbone.sequence_length:
                temp = x[:, -1, self.backbone.temp_feature_idx:self.backbone.temp_feature_idx+1]
            else:
                temp = x[:, :, self.backbone.temp_feature_idx]
        
        median_pred_constrained = self.backbone.melt_constraint(median_pred, temp)
        
        adjustment = median_pred_constrained - median_pred
        quantile_predictions = quantile_predictions + adjustment
        
        quantile_predictions, _ = torch.sort(quantile_predictions, dim=1)
        
        return quantile_predictions
    
    def compute_physics_loss(self, preds, x, y_true, adj=None):
        median_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else self.n_quantiles // 2
        median_pred = preds[:, median_idx]
        
        median_pred_reshaped = median_pred.unsqueeze(1)
        
        return self.backbone.compute_physics_loss(median_pred_reshaped, x, y_true, adj)

class ProbabilisticPhysicsInformedGCNRegressor:
    def __init__(self, input_dim, hidden_dim=256, num_layers=3, dropout=0.1,
                 temp_feature_idx=None, precip_feature_idx=None,
                 elevation_feature_idx=None, day_of_year_idx=None,
                 physics_weight=0.02, sequence_length=30,
                 quantiles=[0.1, 0.5, 0.9]):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.temp_feature_idx = temp_feature_idx
        self.precip_feature_idx = precip_feature_idx
        self.elevation_feature_idx = elevation_feature_idx
        self.day_of_year_idx = day_of_year_idx
        self.physics_weight = physics_weight
        self.quantiles = quantiles
        self.n_quantiles = len(quantiles)
        
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.adjacency_matrix = None
        self.station_coords = None
        self.temp_mean = None
        self.temp_std = None
        
        self.train_loss_history = []
        self.val_loss_history = []
        self.train_quantile_loss_history = []
        self.val_quantile_loss_history = []
        self.train_physics_loss_history = []
        self.val_physics_loss_history = []
    
    def build_graph(self, station_coords, k_neighbors=5):
        self.station_coords = station_coords
        self.adjacency_matrix = build_adjacency_matrix(station_coords, k_neighbors=k_neighbors)
        print(f"📊 Graph structure built: {len(station_coords)} nodes, K={k_neighbors} neighbors")
        return self.adjacency_matrix
    
    def fit(self, X, y, station_coords=None, k_neighbors=5, epochs=20, 
            batch_size=40000, lr=0.001, adj_matrix=None, val_split=0.1):
        print("=" * 80)
        print("🚀 Probabilistic Physics-Informed GCN Training")
        print("=" * 80)
        print(f"📊 Input data: X shape={X.shape}, y shape={y.shape}")
        print(f"📈 Quantiles: {self.quantiles}")
        print(f"🔬 Physics constraints: Non-negativity, Temperature, Mass conservation")
        
        if adj_matrix is not None:
            if isinstance(adj_matrix, torch.Tensor):
                self.adjacency_matrix = adj_matrix
            else:
                self.adjacency_matrix = torch.FloatTensor(adj_matrix)
            print(f"📊 Using provided adjacency matrix: shape={self.adjacency_matrix.shape}")
        elif station_coords is not None:
            self.build_graph(station_coords, k_neighbors=k_neighbors)
        else:
            n_stations = X.shape[1] if X.ndim == 3 else 1
            dummy_coords = np.random.rand(n_stations, 2)
            self.build_graph(dummy_coords, k_neighbors=n_stations)
        
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            use_multi_gpu = torch.cuda.device_count() > 1
            torch.backends.cudnn.benchmark = True
            print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            use_multi_gpu = False
            print("💻 Using CPU")
        
        if X.ndim == 3:
            X_2d = X.reshape(-1, X.shape[-1])
            X_scaled_2d = self.scaler_X.fit_transform(X_2d)
            X_scaled = X_scaled_2d.reshape(X.shape)
            
            temp_mean = None
            temp_std = None
            if self.temp_feature_idx is not None and self.temp_feature_idx < X.shape[2]:
                temp_feature_2d = X_2d[:, self.temp_feature_idx]
                temp_mean = float(np.mean(temp_feature_2d))
                temp_std = float(np.std(temp_feature_2d))
        else:
            X_scaled = self.scaler_X.fit_transform(X)
            temp_mean = None
            temp_std = None
        
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        
        n_samples = len(X_scaled)
        val_size = int(n_samples * val_split)
        np.random.seed(42)
        indices = np.random.permutation(n_samples)
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]
        
        print(f"📊 Data split: Train={len(train_indices):,}, Val={len(val_indices):,}")
        
        self.model = ProbabilisticPhysicsInformedGCN(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            temp_feature_idx=self.temp_feature_idx,
            precip_feature_idx=self.precip_feature_idx,
            elevation_feature_idx=self.elevation_feature_idx,
            day_of_year_idx=self.day_of_year_idx,
            physics_weight=self.physics_weight,
            sequence_length=self.sequence_length,
            quantiles=self.quantiles
        ).to(device)
        
        if use_multi_gpu:
            self.model = nn.DataParallel(self.model)
        
        model_to_set = self.model.module if use_multi_gpu else self.model
        model_to_set.backbone.temp_mean = temp_mean
        model_to_set.backbone.temp_std = temp_std
        self.temp_mean = temp_mean
        self.temp_std = temp_std
        
        self.use_multi_gpu = use_multi_gpu
        
        X_tensor = torch.from_numpy(X_scaled).float()
        y_tensor = torch.from_numpy(y_scaled).float()
        adj_tensor = self.adjacency_matrix.to(device)
        
        del X_scaled, y_scaled
        import gc
        gc.collect()
        
        full_dataset = TensorDataset(X_tensor, y_tensor)
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 10
        
        for epoch in range(epochs):
            self.model.train()
            train_losses = []
            train_quantile_losses = []
            train_physics_losses = []
            
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                
                optimizer.zero_grad()
                
                quantile_preds = self.model(X_batch, adj_tensor)
                
                quantile_loss = multi_quantile_loss(y_batch, quantile_preds, self.quantiles)
                
                model_for_physics = self.model.module if self.use_multi_gpu else self.model
                physics_loss = model_for_physics.compute_physics_loss(
                    quantile_preds, X_batch, y_batch, adj_tensor
                )
                
                total_loss = quantile_loss + self.physics_weight * physics_loss
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_losses.append(total_loss.item())
                train_quantile_losses.append(quantile_loss.item())
                train_physics_losses.append(physics_loss.item() if isinstance(physics_loss, torch.Tensor) else 0.0)
            
            avg_train_loss = np.mean(train_losses)
            avg_train_quantile_loss = np.mean(train_quantile_losses)
            avg_train_physics_loss = np.mean(train_physics_losses)
            
            self.model.eval()
            val_losses = []
            val_quantile_losses = []
            val_physics_losses = []
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    
                    quantile_preds = self.model(X_batch, adj_tensor)
                    
                    quantile_loss = multi_quantile_loss(y_batch, quantile_preds, self.quantiles)
                    model_for_physics = self.model.module if self.use_multi_gpu else self.model
                    physics_loss = model_for_physics.compute_physics_loss(
                        quantile_preds, X_batch, y_batch, adj_tensor
                    )
                    
                    total_loss = quantile_loss + self.physics_weight * physics_loss
                    
                    val_losses.append(total_loss.item())
                    val_quantile_losses.append(quantile_loss.item())
                    val_physics_losses.append(physics_loss.item() if isinstance(physics_loss, torch.Tensor) else 0.0)
            
            avg_val_loss = np.mean(val_losses)
            avg_val_quantile_loss = np.mean(val_quantile_losses)
            avg_val_physics_loss = np.mean(val_physics_losses)
            
            scheduler.step(avg_val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            
            self.train_loss_history.append(avg_train_loss)
            self.val_loss_history.append(avg_val_loss)
            self.train_quantile_loss_history.append(avg_train_quantile_loss)
            self.val_quantile_loss_history.append(avg_val_quantile_loss)
            self.train_physics_loss_history.append(avg_train_physics_loss)
            self.val_physics_loss_history.append(avg_val_physics_loss)
            
            if (epoch + 1) % 1 == 0:
                print(f"📊 Epoch {epoch+1}/{epochs}")
                print(f"   Train Loss: {avg_train_loss:.6f} (Quantile: {avg_train_quantile_loss:.6f}, Physics: {avg_train_physics_loss:.6f})")
                print(f"   Val Loss:   {avg_val_loss:.6f} (Quantile: {avg_val_quantile_loss:.6f}, Physics: {avg_val_physics_loss:.6f})")
                print(f"   LR: {current_lr:.6f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"⏹️  Early stopping at epoch {epoch+1}")
                    break
        
        print("✅ Training completed!")
        self.is_fitted = True
    
    def predict(self, X, batch_size=30000, return_quantiles=True):
        if not hasattr(self, 'is_fitted') or not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        device = next(self.model.parameters()).device
        self.model.eval()
        adj_tensor = self.adjacency_matrix.to(device) if self.adjacency_matrix is not None else None
        
        if X.ndim == 3:
            X_2d = X.reshape(-1, X.shape[-1])
            X_scaled_2d = self.scaler_X.transform(X_2d)
            X_scaled = X_scaled_2d.reshape(X.shape)
        elif X.ndim == 2:
            X_scaled = self.scaler_X.transform(X)
        else:
            raise ValueError(f"Unexpected X shape: {X.shape}")
        
        predictions = []
        with torch.no_grad():
            for i in range(0, len(X_scaled), batch_size):
                end_idx = min(i + batch_size, len(X_scaled))
                X_batch = torch.FloatTensor(X_scaled[i:end_idx]).to(device)
                
                quantile_preds = self.model(X_batch, adj_tensor).cpu().numpy()
                predictions.append(quantile_preds)
        
        all_quantiles = np.concatenate(predictions, axis=0)
        
        all_quantiles_scaled = []
        for q_idx in range(self.n_quantiles):
            q_pred = all_quantiles[:, q_idx]
            q_pred_inv = self.scaler_y.inverse_transform(q_pred.reshape(-1, 1)).flatten()
            q_pred_inv = np.maximum(q_pred_inv, 0)
            all_quantiles_scaled.append(q_pred_inv)
        
        all_quantiles = np.column_stack(all_quantiles_scaled)
        
        if return_quantiles:
            median_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else self.n_quantiles // 2
            lower_idx = 0
            upper_idx = -1
            
            return {
                'lower': all_quantiles[:, lower_idx],
                'median': all_quantiles[:, median_idx],
                'upper': all_quantiles[:, upper_idx],
                'all_quantiles': all_quantiles,
                'quantiles': self.quantiles
            }
        else:
            median_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else self.n_quantiles // 2
            return all_quantiles[:, median_idx]

def compute_picp(y_true: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    coverage = np.sum((y_true >= y_lower) & (y_true <= y_upper))
    return coverage / len(y_true)

def compute_mpiw(y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    return np.mean(y_upper - y_lower)

def compute_cwc(y_true: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray,
                nominal_coverage: float = 0.8, penalty: float = 100.0) -> float:
    picp = compute_picp(y_true, y_lower, y_upper)
    mpiw = compute_mpiw(y_lower, y_upper)
    
    if picp < nominal_coverage:
        penalty_term = penalty
    else:
        penalty_term = 1.0
    
    cwc = mpiw * (1 + penalty_term * np.exp(-penalty * (picp - nominal_coverage)))
    return cwc

def compute_uncertainty_metrics(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                                nominal_coverage: float = 0.8) -> Dict[str, float]:
    y_lower = predictions['lower']
    y_median = predictions['median']
    y_upper = predictions['upper']
    
    picp = compute_picp(y_true, y_lower, y_upper)
    mpiw = compute_mpiw(y_lower, y_upper)
    cwc = compute_cwc(y_true, y_lower, y_upper, nominal_coverage)
    
    coverage_error = abs(picp - nominal_coverage)
    
    r2 = r2_score(y_true, y_median)
    rmse = np.sqrt(mean_squared_error(y_true, y_median))
    mae = mean_absolute_error(y_true, y_median)
    
    relative_mpiw = mpiw / (np.max(y_true) - np.min(y_true)) if np.max(y_true) > np.min(y_true) else 0.0
    
    return {
        'PICP': picp,
        'MPIW': mpiw,
        'CWC': cwc,
        'Coverage_Error': coverage_error,
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'Relative_MPIW': relative_mpiw,
        'Nominal_Coverage': nominal_coverage
    }

def plot_uncertainty_predictions(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                                title: str = "Probabilistic SWE Predictions",
                                save_path: Optional[str] = None, n_samples: int = 1000):
    y_lower = predictions['lower']
    y_median = predictions['median']
    y_upper = predictions['upper']
    
    if len(y_true) > n_samples:
        indices = np.random.choice(len(y_true), n_samples, replace=False)
        y_true = y_true[indices]
        y_lower = y_lower[indices]
        y_median = y_median[indices]
        y_upper = y_upper[indices]
    
    sort_idx = np.argsort(y_true)
    y_true = y_true[sort_idx]
    y_lower = y_lower[sort_idx]
    y_median = y_median[sort_idx]
    y_upper = y_upper[sort_idx]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    ax.fill_between(range(len(y_true)), y_lower, y_upper, alpha=0.3, color='blue', label='Prediction Interval')
    
    ax.plot(range(len(y_true)), y_median, 'b-', linewidth=2, label='Median Prediction', alpha=0.8)
    
    ax.plot(range(len(y_true)), y_true, 'r-', linewidth=1.5, label='True Values', alpha=0.6)
    
    ax.set_xlabel('Sample Index (Sorted by True Value)', fontsize=14, fontweight='bold')
    ax.set_ylabel('SWE (inches)', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved: {save_path}")
    else:
        plt.show()
    plt.close()

def plot_prediction_intervals(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                             title: str = "Prediction Intervals vs True Values",
                             save_path: Optional[str] = None, n_samples: int = 1000):
    y_lower = predictions['lower']
    y_median = predictions['median']
    y_upper = predictions['upper']
    
    if len(y_true) > n_samples:
        indices = np.random.choice(len(y_true), n_samples, replace=False)
        y_true = y_true[indices]
        y_lower = y_lower[indices]
        y_median = y_median[indices]
        y_upper = y_upper[indices]
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    ax.errorbar(y_true, y_median, yerr=[y_median - y_lower, y_upper - y_median],
                fmt='o', alpha=0.5, markersize=3, capsize=2, label='Predictions with Intervals')
    
    min_val = min(np.min(y_true), np.min(y_median))
    max_val = max(np.max(y_true), np.max(y_median))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')
    
    ax.set_xlabel('True SWE (inches)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted SWE (inches)', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved: {save_path}")
    else:
        plt.show()
    plt.close()

def plot_coverage_analysis(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                          quantiles: List[float], save_path: Optional[str] = None):
    all_quantiles = predictions['all_quantiles']
    
    coverage_levels = []
    interval_widths = []
    
    for i in range(len(quantiles) - 1):
        lower_idx = i
        upper_idx = i + 1
        lower_quantile = quantiles[lower_idx]
        upper_quantile = quantiles[upper_idx]
        
        y_lower = all_quantiles[:, lower_idx]
        y_upper = all_quantiles[:, upper_idx]
        
        coverage = compute_picp(y_true, y_lower, y_upper)
        width = compute_mpiw(y_lower, y_upper)
        
        coverage_levels.append(coverage)
        interval_widths.append(width)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    quantile_pairs = [f"{quantiles[i]:.1f}-{quantiles[i+1]:.1f}" for i in range(len(quantiles) - 1)]
    ax1.bar(quantile_pairs, coverage_levels, alpha=0.7, color='steelblue')
    ax1.axhline(y=0.8, color='r', linestyle='--', linewidth=2, label='Target Coverage (80%)')
    ax1.set_xlabel('Quantile Interval', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Coverage Probability', fontsize=12, fontweight='bold')
    ax1.set_title('Prediction Interval Coverage', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2.bar(quantile_pairs, interval_widths, alpha=0.7, color='coral')
    ax2.set_xlabel('Quantile Interval', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Mean Interval Width', fontsize=12, fontweight='bold')
    ax2.set_title('Prediction Interval Width', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved: {save_path}")
    else:
        plt.show()
    plt.close()

def evaluate_probabilistic_model(y_true: np.ndarray, predictions: Dict[str, np.ndarray],
                                quantiles: List[float], output_dir: Optional[str] = None) -> Dict[str, float]:
    print("=" * 80)
    print("📊 Probabilistic Model Evaluation")
    print("=" * 80)
    
    metrics = compute_uncertainty_metrics(y_true, predictions, nominal_coverage=0.8)
    
    print("\n📈 Uncertainty Quantification Metrics:")
    print(f"   Prediction Interval Coverage Probability (PICP): {metrics['PICP']:.4f}")
    print(f"   Mean Prediction Interval Width (MPIW): {metrics['MPIW']:.4f}")
    print(f"   Coverage Width-based Criterion (CWC): {metrics['CWC']:.4f}")
    print(f"   Coverage Error: {metrics['Coverage_Error']:.4f}")
    print(f"   Relative MPIW: {metrics['Relative_MPIW']:.4f}")
    
    print("\n📊 Prediction Accuracy (Median):")
    print(f"   R²: {metrics['R2']:.4f}")
    print(f"   RMSE: {metrics['RMSE']:.4f}")
    print(f"   MAE: {metrics['MAE']:.4f}")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        plot_uncertainty_predictions(
            y_true, predictions,
            title="Probabilistic SWE Predictions with Uncertainty Intervals",
            save_path=os.path.join(output_dir, f"uncertainty_predictions_{timestamp}.png")
        )
        
        plot_prediction_intervals(
            y_true, predictions,
            title="Prediction Intervals vs True Values",
            save_path=os.path.join(output_dir, f"prediction_intervals_{timestamp}.png")
        )
        
        plot_coverage_analysis(
            y_true, predictions, quantiles,
            save_path=os.path.join(output_dir, f"coverage_analysis_{timestamp}.png")
        )
    
    return metrics

def load_and_prepare_data(data_path: str, config: ModelComparisonConfig, 
                         lookback_days: int = 30):
    print("=" * 80)
    print("📥 Loading and Preparing Data")
    print("=" * 80)
    print("📝 Using the SAME data loading pipeline as GCN vs Physics GCN")
    
    data_processor = DataProcessor(config)
    
    cached_data = data_processor._load_from_cache()
    
    if cached_data is not None and config.use_cache:
        print("✅ Using cached data, skipping NetCDF file loading...")
        X_all_ts = cached_data['X_ts']
        y_all_ts = cached_data['y_ts']
        station_ids_all = cached_data.get('station_ids')
        feature_columns = cached_data.get('feature_columns', [])
        timestamps_all = cached_data.get('timestamps')
        
        if station_ids_all is not None:
            selected_stations = sorted(np.unique(station_ids_all).tolist())
        else:
            selected_stations = []
    else:
        print(f"📂 Loading data from: {data_path}")
        df, feature_columns, selected_stations = data_processor.load_netcdf_data()
        X_all_ts, y_all_ts, station_ids_all = data_processor.create_time_series_by_station(
            df, feature_columns, config.lookback_days, selected_stations
        )
        timestamps_all = df['date'].values if 'date' in df.columns else None
    
    print(f"📊 Time series data: X shape={X_all_ts.shape}, y shape={y_all_ts.shape}")
    print(f"📊 Feature dimension: {X_all_ts.shape[1]} (past {config.lookback_days} days × {len(feature_columns)} features)")
    print(f"📈 SWE statistics: mean={y_all_ts.mean():.4f}, std={y_all_ts.std():.4f}")
    non_zero_count = int((y_all_ts > 0).sum())
    print(f"📈 SWE non-zero samples: {non_zero_count:,} / {len(y_all_ts):,}")
    
    if not np.isfinite(y_all_ts).all():
        raise ValueError("❌ Non-finite values (NaN/Inf) found in y_all_ts after preprocessing.")
    if np.allclose(y_all_ts, 0):
        raise ValueError("❌ All swe_value are 0 after preprocessing and time series construction.")
    
    print("\n✂️  Splitting data by stations (same as GCN experiments)...")
    training_data = data_processor.split_by_stations(
        X_all_ts, y_all_ts, station_ids_all, selected_stations
    )
    X_train = training_data['X_train']
    y_train = training_data['y_train']
    X_test = training_data['X_test']
    y_test = training_data['y_test']
    station_ids_train = training_data.get('station_ids_train')
    station_ids_test = training_data.get('station_ids_test')
    train_stations = training_data.get('train_stations', [])
    test_stations = training_data.get('test_stations', [])
    
    timestamps_train = None
    timestamps_test = None
    if timestamps_all is not None:
        train_indices = training_data.get('train_indices')
        test_indices = training_data.get('test_indices')
        if train_indices is not None and test_indices is not None:
            timestamps_train = timestamps_all[train_indices] if len(timestamps_all) == len(X_all_ts) else None
            timestamps_test = timestamps_all[test_indices] if len(timestamps_all) == len(X_all_ts) else None
        else:
            print("⚠️ Warning: Could not split timestamps - indices not available")
    
    print(f"✅ Data split complete:")
    print(f"   Train: {len(X_train):,} samples, {len(train_stations)} stations")
    print(f"   Test:  {len(X_test):,} samples, {len(test_stations)} stations")
    
    del X_all_ts, y_all_ts, station_ids_all
    gc.collect()
    
    print("\n🔧 Building station graph structure (adjacency matrix)...")
    
    graph_data = load_graph_data_from_cache(config, selected_stations)
    
    if graph_data is not None:
        print("✅ Using cached graph data, skipping graph construction...")
        adj_matrix = graph_data['adjacency_matrix']
        station_coords_dict = graph_data['station_coords']
    else:
        print("📊 Building new graph data (will save to cache)...")
        
        if cached_data is None or 'station_coords' not in cached_data:
            print("📊 Getting station coordinates from NetCDF file...")
            df_coords, _, _ = data_processor.load_netcdf_data()
            station_coords_dict = {}
            for station_id in selected_stations:
                station_data = df_coords[df_coords['station_id'] == station_id]
                if len(station_data) > 0:
                    if 'lat' in station_data.columns and 'lon' in station_data.columns:
                        station_coords_dict[station_id] = (
                            station_data['lat'].iloc[0],
                            station_data['lon'].iloc[0]
                        )
                    else:
                        parts = station_id.split('_')
                        if len(parts) == 2:
                            try:
                                lat = float(parts[0])
                                lon = float(parts[1])
                                station_coords_dict[station_id] = (lat, lon)
                            except:
                                station_coords_dict[station_id] = (0.0, 0.0)
                        else:
                            station_coords_dict[station_id] = (0.0, 0.0)
            del df_coords
            gc.collect()
        else:
            station_coords_dict = cached_data.get('station_coords', {})
        
        all_station_coords = np.array([station_coords_dict.get(sid, (0.0, 0.0)) for sid in selected_stations])
        
        print(f"📊 Building graph with K={config.gcn_k_neighbors} neighbors...")
        adj_matrix = kneighbors_graph(
            all_station_coords,
            n_neighbors=config.gcn_k_neighbors,
            mode='connectivity',
            include_self=True
        ).toarray()
        
        adj_matrix = (adj_matrix + adj_matrix.T) / 2
        adj_matrix = (adj_matrix > 0).astype(np.float32)
        
        print(f"✅ Adjacency matrix built: shape={adj_matrix.shape}, connections={int(adj_matrix.sum())}")
        
        save_graph_data_to_cache(config, selected_stations, adj_matrix, station_coords_dict)
    
    train_station_coords = np.array([
        station_coords_dict.get(sid, (0.0, 0.0)) 
        for sid in train_stations
    ])
    
    n_features = len(feature_columns)
    X_train_ts = X_train.reshape(-1, config.lookback_days, n_features)
    X_test_ts = X_test.reshape(-1, config.lookback_days, n_features)
    
    print(f"📊 GCN input data (full time series): Train shape={X_train_ts.shape}, Test shape={X_test_ts.shape}")
    print(f"   ✅ Using full {config.lookback_days}-day time series")
    
    del X_train, X_test
    gc.collect()
    
    temp_feature_idx = None
    precip_feature_idx = None
    elevation_feature_idx = None
    day_of_year_idx = None
    
    for i, col in enumerate(feature_columns):
        col_lower = col.lower()
        if 'temperature' in col_lower or 'temp' in col_lower:
            if temp_feature_idx is None:
                temp_feature_idx = i
        if 'precipitation' in col_lower or 'precip' in col_lower:
            if precip_feature_idx is None:
                precip_feature_idx = i
        if 'elevation' in col_lower:
            if elevation_feature_idx is None:
                elevation_feature_idx = i
        if 'day_of_year_sin' in col_lower:
            day_of_year_idx = i
    
    print(f"\n📊 Feature indices for physics constraints:")
    print(f"   Temperature: {temp_feature_idx}")
    print(f"   Precipitation: {precip_feature_idx}")
    print(f"   Elevation: {elevation_feature_idx}")
    print(f"   Day of year: {day_of_year_idx}")
    
    return {
        'X_train': X_train_ts,
        'y_train': y_train,
        'X_test': X_test_ts,
        'y_test': y_test,
        'timestamps_train': timestamps_train,
        'timestamps_test': timestamps_test,
        'station_ids_train': station_ids_train,
        'station_ids_test': station_ids_test,
        'station_coords': train_station_coords,
        'adjacency_matrix': adj_matrix,
        'feature_columns': feature_columns,
        'temp_feature_idx': temp_feature_idx,
        'precip_feature_idx': precip_feature_idx,
        'elevation_feature_idx': elevation_feature_idx,
        'day_of_year_idx': day_of_year_idx,
        'n_features': n_features,
        'lookback_days': config.lookback_days,
        'selected_stations': selected_stations,
        'train_stations': train_stations,
        'test_stations': test_stations
    }

def train_probabilistic_model(data_dict: dict, config: dict, output_dir: str):
    print("=" * 80)
    print("🚀 Training Probabilistic Physics-Informed GCN")
    print("=" * 80)
    
    model = ProbabilisticPhysicsInformedGCNRegressor(
        input_dim=data_dict['n_features'],
        hidden_dim=config.get('hidden_dim', 256),
        num_layers=config.get('num_layers', 3),
        dropout=config.get('dropout', 0.1),
        temp_feature_idx=data_dict['temp_feature_idx'],
        precip_feature_idx=data_dict['precip_feature_idx'],
        elevation_feature_idx=data_dict['elevation_feature_idx'],
        day_of_year_idx=data_dict['day_of_year_idx'],
        physics_weight=config.get('physics_weight', 0.02),
        sequence_length=data_dict['lookback_days'],
        quantiles=config.get('quantiles', [0.1, 0.5, 0.9])
    )
    
    model.fit(
        X=data_dict['X_train'],
        y=data_dict['y_train'],
        station_coords=data_dict['station_coords'],
        k_neighbors=config.get('k_neighbors', 5),
        epochs=config.get('epochs', 20),
        batch_size=config.get('batch_size', 40000),
        lr=config.get('lr', 0.001),
        adj_matrix=data_dict.get('adjacency_matrix'),
        val_split=config.get('val_split', 0.1)
    )
    
    print("\n🔮 Making predictions on test set...")
    test_predictions = model.predict(data_dict['X_test'], return_quantiles=True)
    train_predictions = model.predict(data_dict['X_train'], return_quantiles=True)
    
    print("\n📊 Evaluating model...")
    test_metrics = evaluate_probabilistic_model(
        data_dict['y_test'],
        test_predictions,
        model.quantiles,
        output_dir=os.path.join(output_dir, 'figures')
    )
    
    train_metrics = compute_uncertainty_metrics(
        data_dict['y_train'],
        train_predictions,
        nominal_coverage=0.8
    )
    
    print("\n" + "=" * 80)
    print("📈 Model Performance Summary")
    print("=" * 80)
    print("\nTest Set Metrics:")
    print(f"   R²: {test_metrics['R2']:.4f}")
    print(f"   RMSE: {test_metrics['RMSE']:.4f}")
    print(f"   MAE: {test_metrics['MAE']:.4f}")
    print(f"   PICP: {test_metrics['PICP']:.4f}")
    print(f"   MPIW: {test_metrics['MPIW']:.4f}")
    print(f"   CWC: {test_metrics['CWC']:.4f}")
    
    print("\nTrain Set Metrics:")
    print(f"   R²: {train_metrics['R2']:.4f}")
    print(f"   RMSE: {train_metrics['RMSE']:.4f}")
    print(f"   MAE: {train_metrics['MAE']:.4f}")
    print(f"   PICP: {train_metrics['PICP']:.4f}")
    print(f"   MPIW: {train_metrics['MPIW']:.4f}")
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results = {
        'test_metrics': test_metrics,
        'train_metrics': train_metrics,
        'model_config': config,
        'quantiles': model.quantiles,
        'timestamp': timestamp_str
    }
    
    results_path = os.path.join(output_dir, f"probabilistic_results_{timestamp_str}.pkl")
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n💾 Metrics and config saved to: {results_path}")
    
    print("\n💾 Saving detailed prediction data for figure generation...")
    
    test_data = {
        'X_test': data_dict['X_test'],
        'y_true': data_dict['y_test'],
        'y_pred_quantiles': test_predictions['all_quantiles'],
        'y_pred_lower': test_predictions['lower'],
        'y_pred_median': test_predictions['median'],
        'y_pred_upper': test_predictions['upper'],
        'quantiles': model.quantiles,
        'timestamps': data_dict.get('timestamps_test'),
        'station_ids': data_dict.get('station_ids_test'),
        'feature_columns': data_dict['feature_columns'],
        'test_stations': data_dict['test_stations'],
    }
    
    test_data_path = os.path.join(output_dir, f"probabilistic_test_data_{timestamp_str}.pkl")
    with open(test_data_path, 'wb') as f:
        pickle.dump(test_data, f)
    print(f"   ✓ Test set data saved to: {test_data_path}")
    
    train_data = {
        'X_train': data_dict['X_train'],
        'y_true': data_dict['y_train'],
        'y_pred_quantiles': train_predictions['all_quantiles'],
        'y_pred_lower': train_predictions['lower'],
        'y_pred_median': train_predictions['median'],
        'y_pred_upper': train_predictions['upper'],
        'quantiles': model.quantiles,
        'timestamps': data_dict.get('timestamps_train'),
        'station_ids': data_dict.get('station_ids_train'),
        'feature_columns': data_dict['feature_columns'],
        'train_stations': data_dict['train_stations'],
    }
    
    train_data_path = os.path.join(output_dir, f"probabilistic_train_data_{timestamp_str}.pkl")
    with open(train_data_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   ✓ Train set data saved to: {train_data_path}")
    
    print("\n📊 Saved data summary:")
    print(f"   Test samples: {len(data_dict['y_test']):,}")
    print(f"   Train samples: {len(data_dict['y_train']):,}")
    print(f"   Quantiles: {model.quantiles}")
    print(f"   Features: {len(data_dict['feature_columns'])}")
    if data_dict.get('timestamps_test') is not None:
        print(f"   ✓ Timestamps included")
    else:
        print(f"   ⚠️ Timestamps not available")
    
    return model, test_predictions, train_predictions, results

def main():
    parser = argparse.ArgumentParser(
        description='Probabilistic SWE Forecasting with Uncertainty Quantification Experiments'
    )
    parser.add_argument('--data-path', type=str, 
                       default='/home/chetana/data/gridmet_test_run/train_bttf_2002_2024_valid_stations.nc',
                       help='Path to data file (NetCDF or CSV) - SAME as GCN experiments')
    parser.add_argument('--output-dir', type=str, default='/home/chetana/data/swe_bttf/probabilistic_swe',
                       help='Output directory for results and figures')
    parser.add_argument('--cache-dir', type=str, default='/home/chetana/data/swe_bttf/cache/',
                       help='Cache directory - SAME as GCN experiments')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=40000,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--physics-weight', type=float, default=0.02,
                       help='Physics loss weight')
    parser.add_argument('--k-neighbors', type=int, default=5,
                       help='K-nearest neighbors for graph')
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=3,
                       help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--lookback-days', type=int, default=30,
                       help='Time series lookback window (SAME as GCN experiments)')
    parser.add_argument('--quantiles', type=str, default='0.1,0.5,0.9',
                       help='Comma-separated list of quantiles (e.g., 0.1,0.5,0.9)')
    
    args = parser.parse_args()
    
    quantiles = [float(q.strip()) for q in args.quantiles.split(',')]
    quantiles = sorted(quantiles)
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'models'), exist_ok=True)
    
    config = ModelComparisonConfig()
    config.data_path = args.data_path
    config.cache_dir = args.cache_dir
    config.use_cache = True
    config.lookback_days = args.lookback_days
    config.gcn_hidden_dim = args.hidden_dim
    config.gcn_num_layers = args.num_layers
    config.gcn_dropout = args.dropout
    config.gcn_k_neighbors = args.k_neighbors
    
    train_config = {
        'hidden_dim': args.hidden_dim,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'physics_weight': args.physics_weight,
        'k_neighbors': args.k_neighbors,
        'quantiles': quantiles,
        'val_split': 0.1
    }
    
    print("=" * 80)
    print("Probabilistic Snow Water Equivalent Forecasting")
    print("with Uncertainty Quantification")
    print("A Physics-Informed Deep Learning Approach")
    print("=" * 80)
    print(f"\n📋 Experiment Configuration:")
    print(f"   Data path: {args.data_path}")
    print(f"   Output dir: {args.output_dir}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Physics weight: {args.physics_weight}")
    print(f"   Quantiles: {quantiles}")
    print(f"   Lookback days: {args.lookback_days}")
    print("=" * 80)
    
    try:
        data_dict = load_and_prepare_data(
            args.data_path,
            config,
            lookback_days=args.lookback_days
        )
        
        model, test_predictions, train_predictions, results = train_probabilistic_model(
            data_dict,
            train_config,
            args.output_dir
        )
        
        print("\n" + "=" * 80)
        print("✅ Experiments Completed Successfully!")
        print("=" * 80)
        print(f"\n📁 Results saved to: {args.output_dir}")
        print(f"📊 Figures saved to: {os.path.join(args.output_dir, 'figures')}")
        
    except Exception as e:
        print(f"\n❌ Error during experiments: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())