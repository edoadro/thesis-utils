"""
Spatiotemporal Graph Neural Network Models for CPC Forecasting
Extracted from other_models.ipynb

This module contains 8 state-of-the-art spatio-temporal graph neural network models
for forecasting keyword CPC (Cost Per Click) values. The models operate on graph-structured
time series data where keywords are nodes and edges represent similarity relationships.

Models included:
    1. DCRNNSpatioTemporalModel - Diffusion Convolutional Recurrent Neural Network
    2. STGCNModel - Spatio-Temporal Graph Convolutional Network
    3. STConvWrapper - Spatio-Temporal Convolution with Attention
    4. A3TGCNWrapper - Attention Temporal Graph Convolutional Network
    5. GConvLSTMWrapper - Graph Convolutional LSTM
    6. MTGNNWrapper - Multivariate Time Series Graph Neural Network
    7. AGCRNModel - Adaptive Graph Convolutional Recurrent Network (from tsl)
    8. GraphWaveNetModel - Graph WaveNet (from tsl)
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

# PyTorch Geometric imports
from torch_geometric.nn import ChebConv
from torch_geometric.utils import add_self_loops

# PyTorch Geometric Temporal imports
from torch_geometric_temporal.nn.recurrent import DCRNN as DCRNNCell
from torch_geometric_temporal.nn.recurrent import A3TGCN
from torch_geometric_temporal.nn.recurrent import GConvLSTM
from torch_geometric_temporal.nn.attention import STConv
from torch_geometric_temporal.nn.attention import MTGNN

# TSL (Torch Spatiotemporal) imports
from tsl.nn.models.stgn import AGCRNModel, GraphWaveNetModel


# =============================================================================
# Model 1: DCRNN (Diffusion Convolutional Recurrent Neural Network)
# =============================================================================

class DCRNNSpatioTemporalModel(nn.Module):
    """
    Diffusion Convolutional Recurrent Neural Network for spatio-temporal forecasting.

    Captures diffusion patterns across the keyword graph over time using recurrent cells.
    Uses two stacked DCRNN layers with dropout regularization.

    Args:
        in_channels (int): Number of input features per node
        hidden_channels (int): Number of hidden units in recurrent layers
        out_channels (int): Number of output features (typically 1 for CPC prediction)
        k_hops (int): Number of diffusion steps for graph convolution (default: 2)
    """
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, k_hops: int = 2):
        super(DCRNNSpatioTemporalModel, self).__init__()
        self.recurrent1 = DCRNNCell(in_channels, hidden_channels, K=k_hops)
        self.recurrent2 = DCRNNCell(hidden_channels, hidden_channels, K=k_hops)
        self.linear = nn.Linear(hidden_channels, out_channels)
        self.dropout_layer = nn.Dropout(p=0.3)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for a single timestep.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges] (optional)

        Returns:
            Predictions [num_nodes, out_channels]
        """
        # First recurrent layer (no ReLU to preserve hidden state)
        h1 = self.recurrent1(x, edge_index, edge_weight)
        h1 = self.dropout_layer(h1)

        # Second recurrent layer
        h2 = self.recurrent2(h1, edge_index, edge_weight)
        h2 = self.dropout_layer(h2)

        # Output projection
        out = self.linear(h2)
        return out


# =============================================================================
# Model 2: STGCN (Spatio-Temporal Graph Convolutional Network)
# =============================================================================

class STGCNModel(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Network.

    Alternates between spatial graph convolutions (using Chebyshev polynomials) and
    temporal convolutions to capture spatio-temporal dependencies.

    Args:
        num_features (int): Number of input features per node
        hidden_channels (int): Number of hidden channels (default: 64)
        K (int): Chebyshev polynomial order for graph convolution (default: 3)
    """
    def __init__(self, num_features: int, hidden_channels: int = 64, K: int = 3):
        super(STGCNModel, self).__init__()

        # Spatial: Chebyshev Graph Convolution
        self.spatial_conv1 = ChebConv(num_features, hidden_channels, K=K)
        self.spatial_conv2 = ChebConv(hidden_channels, hidden_channels, K=K)

        # Temporal: 1D Convolution over time
        self.temporal_conv1 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.temporal_conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)

        # Output layer
        self.output_conv = nn.Linear(hidden_channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass processing batched spatio-temporal data.

        Args:
            x: Node features [batch, time, nodes, features]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges] (optional)

        Returns:
            Predictions [batch, 1, nodes, 1]
        """
        batch_size, time_steps, num_nodes, num_features = x.shape

        # Process each timestep with spatial convolution
        temporal_outputs = []
        for t in range(time_steps):
            x_t = x[:, t, :, :]  # [batch, nodes, features]
            x_t_flat = x_t.reshape(-1, num_features)  # [batch*nodes, features]

            # Create batched edge_index (repeat for each batch)
            batch_edge_index = []
            batch_edge_weight = []
            for b in range(batch_size):
                offset = b * num_nodes
                batch_edge_index.append(edge_index + offset)
                if edge_weight is not None:
                    batch_edge_weight.append(edge_weight)

            batch_edge_index = torch.cat(batch_edge_index, dim=1)
            if edge_weight is not None:
                batch_edge_weight = torch.cat(batch_edge_weight)
            else:
                batch_edge_weight = None

            # Apply spatial convolution
            h = self.spatial_conv1(x_t_flat, batch_edge_index, batch_edge_weight)
            h = self.relu(h)
            h = self.dropout(h)
            h = self.spatial_conv2(h, batch_edge_index, batch_edge_weight)
            h = self.relu(h)

            # Reshape back to [batch, nodes, hidden]
            h = h.reshape(batch_size, num_nodes, -1)
            temporal_outputs.append(h)

        # Stack temporal outputs: [batch, time, nodes, hidden]
        h_temporal = torch.stack(temporal_outputs, dim=1)

        # Apply temporal convolution
        h_temporal = h_temporal.permute(0, 2, 3, 1)  # [batch, nodes, hidden, time]
        batch_size, num_nodes, hidden_dim, time_steps = h_temporal.shape

        # Flatten batch and nodes for temporal conv
        h_temporal = h_temporal.reshape(batch_size * num_nodes, hidden_dim, time_steps)

        # Apply temporal convolutions
        h_temporal = self.temporal_conv1(h_temporal)
        h_temporal = self.relu(h_temporal)
        h_temporal = self.temporal_conv2(h_temporal)
        h_temporal = self.relu(h_temporal)

        # Take last timestep
        h_final = h_temporal[:, :, -1]  # [batch*nodes, hidden]

        # Apply output layer
        out = self.output_conv(h_final)  # [batch*nodes, 1]

        # Reshape to [batch, 1, nodes, 1]
        out = out.reshape(batch_size, num_nodes, 1)
        out = out.unsqueeze(1)

        return out


# =============================================================================
# Model 3: STConv (Spatio-Temporal Convolution with Attention)
# =============================================================================

class STConvWrapper(nn.Module):
    """
    Spatio-Temporal Convolution wrapper using attention mechanisms.

    Uses STConv blocks that combine spatial and temporal attention to capture
    complex spatio-temporal patterns in the data.

    Args:
        num_nodes (int): Number of nodes in the graph
        num_features (int): Number of input features per node
        hidden_channels (int): Number of hidden channels (default: 64)
        kernel_size (int): Temporal kernel size (default: 3)
        K (int): Chebyshev polynomial order (default: 3)
    """
    def __init__(self, num_nodes: int, num_features: int, hidden_channels: int = 64,
                 kernel_size: int = 3, K: int = 3):
        super(STConvWrapper, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_channels = hidden_channels

        self.stconv1 = STConv(
            num_nodes=num_nodes,
            in_channels=num_features,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            K=K,
            normalization='sym'
        )

        self.stconv2 = STConv(
            num_nodes=num_nodes,
            in_channels=hidden_channels,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            K=K,
            normalization='sym'
        )

        self.fc = nn.Linear(hidden_channels, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with STConv blocks.

        Args:
            x: Node features [batch, time, nodes, features]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges] (optional)

        Returns:
            Predictions [batch, 1, nodes, 1]
        """
        # Apply STConv blocks
        h = self.stconv1(x, edge_index, edge_weight)
        h = self.relu(h)
        h = self.dropout(h)

        h = self.stconv2(h, edge_index, edge_weight)
        h = self.relu(h)
        h = self.dropout(h)

        # Robust output handling - find dimensions by size
        dims = h.shape
        node_dim = -1
        channel_dim = -1

        for i, d in enumerate(dims):
            if d == self.num_nodes:
                node_dim = i
            elif d == self.hidden_channels:
                channel_dim = i

        # Safety fallback
        if node_dim == -1: node_dim = 2
        if channel_dim == -1: channel_dim = 1

        # Find the time dimension
        time_dim = [i for i in range(4) if i not in [0, node_dim, channel_dim]][0]

        # Permute to [batch, nodes, channels, time]
        h = h.permute(0, node_dim, channel_dim, time_dim)

        # Take last timestep
        h = h[..., -1]  # [batch, nodes, channels]

        # Apply final linear layer
        out = self.fc(h)  # [batch, nodes, 1]

        # Reshape to [batch, 1, nodes, 1]
        out = out.unsqueeze(1)

        return out


# =============================================================================
# Model 4: A3TGCN (Attention Temporal Graph Convolutional Network)
# =============================================================================

class A3TGCNWrapper(nn.Module):
    """
    Attention Temporal Graph Convolutional Network wrapper.

    Applies attention mechanisms to temporal sequences on graph-structured data,
    allowing the model to focus on the most relevant time steps.

    Args:
        num_features (int): Number of input features per node
        hidden_size (int): Size of hidden representations (default: 64)
        periods (int): Number of time periods to process (default: 12)
    """
    def __init__(self, num_features: int, hidden_size: int = 64, periods: int = 12):
        super(A3TGCNWrapper, self).__init__()
        self.hidden_size = hidden_size

        self.a3tgcn = A3TGCN(
            in_channels=num_features,
            out_channels=hidden_size,
            periods=periods
        )

        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with temporal attention.

        Args:
            x: Node features [batch, time, nodes, features]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges] (optional)

        Returns:
            Predictions [batch, 1, nodes, 1]
        """
        batch_size = x.shape[0]
        outputs = []

        # Process each sample in the batch separately
        for i in range(batch_size):
            # Get single sample: [time, nodes, features]
            sample = x[i]

            # Permute to [nodes, features, time] (required by A3TGCN)
            sample = sample.permute(1, 2, 0)

            # Pass through A3TGCN (time is aggregated by attention)
            h = self.a3tgcn(sample, edge_index, edge_weight)  # [nodes, hidden]

            outputs.append(h)

        # Stack batch: [batch, nodes, hidden]
        h = torch.stack(outputs, dim=0)

        # Output layer
        out = self.linear(h)  # [batch, nodes, 1]

        # Reshape to [batch, 1, nodes, 1]
        out = out.unsqueeze(1)

        return out


# =============================================================================
# Model 5: GConvLSTM (Graph Convolutional LSTM)
# =============================================================================

class GConvLSTMWrapper(nn.Module):
    """
    Graph Convolutional LSTM wrapper.

    Combines graph convolutions with LSTM cells to capture long-term temporal
    dependencies on graph-structured data.

    Args:
        num_features (int): Number of input features per node
        hidden_size (int): Size of LSTM hidden state (default: 64)
        K (int): Number of hops for graph convolution (default: 2)
    """
    def __init__(self, num_features: int, hidden_size: int = 64, K: int = 2):
        super(GConvLSTMWrapper, self).__init__()
        self.hidden_size = hidden_size

        self.gconv_lstm = GConvLSTM(
            in_channels=num_features,
            out_channels=hidden_size,
            K=K
        )

        self.linear = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with graph convolutional LSTM.

        Args:
            x: Node features [batch, time, nodes, features]
            edge_index: Graph connectivity [2, num_edges]
            edge_weight: Edge weights [num_edges] (optional)

        Returns:
            Predictions [batch, 1, nodes, 1]
        """
        batch_size, time_steps, num_nodes, num_features = x.shape
        batch_outputs = []

        # Process each sample in the batch
        for b in range(batch_size):
            # Initialize hidden (H) and cell (C) states
            H, C = None, None

            # Process sequence step-by-step
            for t in range(time_steps):
                x_t = x[b, t, :, :]  # [nodes, features]
                H, C = self.gconv_lstm(x_t, edge_index, edge_weight, H, C)

            # H is the hidden state of the last timestep
            batch_outputs.append(H)

        # Stack batch: [batch, nodes, hidden]
        output = torch.stack(batch_outputs, dim=0)

        out = self.dropout(output)
        out = self.linear(out)  # [batch, nodes, 1]

        # Reshape to [batch, 1, nodes, 1]
        out = out.unsqueeze(1)

        return out


# =============================================================================
# Model 6: MTGNN (Multivariate Time Series Graph Neural Network)
# =============================================================================

class MTGNNWrapper(nn.Module):
    """
    Multivariate Time Series Graph Neural Network wrapper.

    Advanced model that learns graph structure adaptively while handling multivariate
    time series with various temporal scales using dilated convolutions and mix-hop propagation.

    Args:
        num_nodes (int): Number of nodes in the graph
        num_features (int): Number of input features per node
        seq_length (int): Length of input sequences
        horizon (int): Forecast horizon
        hidden_size (int): Base hidden size (default: 32)
        dropout (float): Dropout rate (default: 0.3)
    """
    def __init__(self, num_nodes: int, num_features: int, seq_length: int, horizon: int,
                 hidden_size: int = 32, dropout: float = 0.3):
        super(MTGNNWrapper, self).__init__()

        self.mtgnn = MTGNN(
            gcn_true=True,
            build_adj=True,
            gcn_depth=2,
            num_nodes=num_nodes,
            kernel_set=[2, 3],  # Small kernels for short sequences
            kernel_size=2,
            layers=2,
            dropout=dropout,
            subgraph_size=20,
            node_dim=40,
            dilation_exponential=1,
            conv_channels=hidden_size,
            residual_channels=hidden_size,
            skip_channels=hidden_size * 2,
            end_channels=hidden_size * 4,
            seq_length=seq_length,
            in_dim=num_features,
            out_dim=horizon,
            propalpha=0.05,
            tanhalpha=3,
            layer_norm_affline=True
        )

    def forward(self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with adaptive graph learning.

        Args:
            x: Node features [batch, time, nodes, features]
            edge_index: Graph connectivity (optional, model learns its own)
            edge_weight: Edge weights (optional)

        Returns:
            Predictions [batch, horizon, nodes, 1]
        """
        # MTGNN expects [batch, features, nodes, time]
        x = x.permute(0, 3, 2, 1)

        # Forward pass
        out = self.mtgnn(x)

        # Reshape to [batch, nodes, horizon, features] and add feature dim
        out = out.permute(0, 2, 3, 1).unsqueeze(-1)

        return out


# =============================================================================
# Default Model Configurations
# =============================================================================

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    'DCRNN': {
        'class': DCRNNSpatioTemporalModel,
        'params': {
            'in_channels': 14,
            'hidden_channels': 128,
            'out_channels': 1,
            'k_hops': 2
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 500,
            'batch_size': None,  # Uses sequential training
        },
        'description': 'Diffusion Convolutional Recurrent Neural Network - captures diffusion patterns across graphs'
    },

    'STGCN': {
        'class': STGCNModel,
        'params': {
            'num_features': 14,
            'hidden_channels': 64,
            'K': 3
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'sequence_length': 12,
            'forecast_horizon': 1
        },
        'description': 'Spatio-Temporal Graph Convolutional Network - alternates spatial and temporal convolutions'
    },

    'STConv': {
        'class': STConvWrapper,
        'params': {
            'num_nodes': 1811,
            'num_features': 14,
            'hidden_channels': 64,
            'kernel_size': 3,
            'K': 3
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'sequence_length': 12,
            'forecast_horizon': 1
        },
        'description': 'Spatio-Temporal Convolution with attention mechanisms'
    },

    'A3TGCN': {
        'class': A3TGCNWrapper,
        'params': {
            'num_features': 14,
            'hidden_size': 64,
            'periods': 12
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'sequence_length': 12,
            'forecast_horizon': 1
        },
        'description': 'Attention Temporal Graph Convolutional Network - uses attention over time'
    },

    'GConvLSTM': {
        'class': GConvLSTMWrapper,
        'params': {
            'num_features': 14,
            'hidden_size': 64,
            'K': 2
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'sequence_length': 12,
            'forecast_horizon': 1
        },
        'description': 'Graph Convolutional LSTM - combines graph convolutions with LSTM cells'
    },

    'MTGNN': {
        'class': MTGNNWrapper,
        'params': {
            'num_nodes': 1811,
            'num_features': 14,
            'seq_length': 12,
            'horizon': 1,
            'hidden_size': 32,
            'dropout': 0.3
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 16
        },
        'description': 'Multivariate Time Series GNN - learns adaptive graph structure with dilated convolutions'
    },

    'AGCRN': {
        'class': AGCRNModel,
        'params': {
            'input_size': 14,
            'output_size': 1,
            'n_nodes': 1811,
            'horizon': 1,
            'hidden_size': 64,
            'n_layers': 2
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 16,
            'sequence_length': 12
        },
        'description': 'Adaptive Graph Convolutional Recurrent Network - learns adaptive graph structure (from tsl)'
    },

    'GraphWaveNet': {
        'class': GraphWaveNetModel,
        'params': {
            'input_size': 14,
            'output_size': 1,
            'n_nodes': 1811,
            'horizon': 1,
            'hidden_size': 64,
            'dropout': 0.3
        },
        'training': {
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'sequence_length': 12
        },
        'description': 'Graph WaveNet - combines graph convolutions with WaveNet-style dilated convolutions (from tsl)'
    }
}


# =============================================================================
# Model Factory Function
# =============================================================================

def get_model(model_name: str, device: str = 'cpu', **override_params) -> nn.Module:
    """
    Factory function to instantiate models by name with their default configurations.

    Args:
        model_name (str): Name of the model (must be in MODEL_CONFIGS)
        device (str): Device to place the model on ('cpu' or 'cuda')
        **override_params: Parameters to override from the default configuration

    Returns:
        nn.Module: Instantiated model moved to the specified device

    Example:
        >>> model = get_model('DCRNN', device='cuda', hidden_channels=256)
        >>> model = get_model('AGCRN', device='cpu', n_nodes=2000)
    """
    if model_name not in MODEL_CONFIGS:
        available = ', '.join(MODEL_CONFIGS.keys())
        raise ValueError(f"Model '{model_name}' not found. Available models: {available}")

    config = MODEL_CONFIGS[model_name]
    model_class = config['class']

    # Merge default params with overrides
    params = {**config['params'], **override_params}

    # Instantiate and move to device
    model = model_class(**params)
    model = model.to(device)

    return model


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get the full configuration dictionary for a model.

    Args:
        model_name (str): Name of the model

    Returns:
        Dict[str, Any]: Configuration dictionary containing params, training config, and description

    Example:
        >>> config = get_model_config('DCRNN')
        >>> print(config['description'])
        >>> learning_rate = config['training']['learning_rate']
    """
    if model_name not in MODEL_CONFIGS:
        available = ', '.join(MODEL_CONFIGS.keys())
        raise ValueError(f"Model '{model_name}' not found. Available models: {available}")

    return MODEL_CONFIGS[model_name]


def list_models() -> list:
    """
    Get a list of all available model names.

    Returns:
        list: List of model names

    Example:
        >>> models = list_models()
        >>> print(models)
        ['DCRNN', 'STGCN', 'STConv', 'A3TGCN', 'GConvLSTM', 'MTGNN', 'AGCRN', 'GraphWaveNet']
    """
    return list(MODEL_CONFIGS.keys())
