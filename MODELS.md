# Spatio-Temporal Graph Neural Network Models

This document provides comprehensive documentation for the 8 state-of-the-art spatio-temporal graph neural network models implemented in `models.py` for CPC (Cost Per Click) forecasting.

## Table of Contents

- [Overview](#overview)
- [Data and Task Description](#data-and-task-description)
- [Models](#models)
  - [1. DCRNN](#1-dcrnn-diffusion-convolutional-recurrent-neural-network)
  - [2. STGCN](#2-stgcn-spatio-temporal-graph-convolutional-network)
  - [3. STConv](#3-stconv-spatio-temporal-convolution-with-attention)
  - [4. A3TGCN](#4-a3tgcn-attention-temporal-graph-convolutional-network)
  - [5. GConvLSTM](#5-gconvlstm-graph-convolutional-lstm)
  - [6. MTGNN](#6-mtgnn-multivariate-time-series-graph-neural-network)
  - [7. AGCRN](#7-agcrn-adaptive-graph-convolutional-recurrent-network)
  - [8. Graph WaveNet](#8-graph-wavenet)
- [Usage Guide](#usage-guide)
- [Configuration Management](#configuration-management)

---

## Overview

The task is **spatio-temporal forecasting** of keyword CPC values in online advertising. The models predict the next week's CPC value for advertising keywords using:

- **Graph structure**: Keywords are nodes, edges represent similarity relationships
- **Time series data**: Historical weekly data with 14 features per keyword
- **Forecast horizon**: 1 week ahead (next week's CPC)
- **Look-back window**: 12 weeks of historical data

All models leverage both the graph structure (spatial relationships between keywords) and temporal patterns (how CPC evolves over time).

---

## Data and Task Description

### Input Features (14 features per node per timestep)

1. **cpc_week** - Current week's CPC value
2. **impressions_sum** - Total impressions for the keyword
3. **adclicks_sum** - Total ad clicks for the keyword
4. **avg_sim_top25_this_week** - Average similarity to top 25 performing keywords (current week)
5. **avg_sim_top25_last_week** - Average similarity to top 25 performing keywords (last week)
6. **n_sim_this_week** - Number of similar keywords (current week)
7. **n_sim_last_week** - Number of similar keywords (last week)
8. **dev_desktop_pct** - Desktop device traffic percentage
9. **dev_mobile_pct** - Mobile device traffic percentage
10. **dev_tablet_pct** - Tablet device traffic percentage
11. **st_branded_pct** - Branded search traffic percentage
12. **st_generic_pct** - Generic search traffic percentage
13. **cpc_lag_1** - CPC value lagged by 1 week
14. **cpc_delta_1** - CPC change from previous week

### Target Variable

- **target_cpc** - Next week's CPC value (1-week ahead forecast)

### Graph Structure

- **Nodes**: ~1,811 keywords
- **Edges**: Similarity-based connections between keywords
- **Edge weights**: Represent strength of similarity relationship

### Task

Predict `target_cpc` (next week's CPC) given:
- 12 weeks of historical data for all 14 features
- Graph structure showing keyword relationships

---

## Models

### 1. DCRNN (Diffusion Convolutional Recurrent Neural Network)

**Architecture**: Combines diffusion-based graph convolutions with recurrent neural networks to model information propagation across the graph over time.

**Key Components**:
- 2 stacked DCRNN layers (recurrent cells with graph diffusion)
- Dropout regularization (p=0.3)
- Linear output projection

**When to Use**:
- When you believe information "diffuses" through the keyword graph over time
- When modeling how changes in one keyword's CPC affect neighboring keywords
- For capturing dynamic spatial dependencies

**Hyperparameters**:
```python
{
    'in_channels': 14,        # Number of input features
    'hidden_channels': 128,   # Hidden state size
    'out_channels': 1,        # Output size (CPC prediction)
    'k_hops': 2              # Number of diffusion steps (how far information spreads)
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 500
- Batch size: Sequential (processes one timestep at a time)

**References**:
- Paper: "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting" (Li et al., 2018)

---

### 2. STGCN (Spatio-Temporal Graph Convolutional Network)

**Architecture**: Alternates between spatial graph convolutions (using Chebyshev polynomials) and temporal 1D convolutions to efficiently capture spatio-temporal patterns.

**Key Components**:
- 2 Chebyshev graph convolutional layers (spatial)
- 2 temporal 1D convolutional layers
- ReLU activations and dropout
- Linear output layer

**When to Use**:
- When you want explicit separation of spatial and temporal processing
- For computationally efficient modeling with fixed graph structure
- When Chebyshev polynomial approximation of graph filters is appropriate

**Hyperparameters**:
```python
{
    'num_features': 14,       # Number of input features
    'hidden_channels': 64,    # Hidden dimension
    'K': 3                    # Chebyshev polynomial order (controls receptive field)
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Sequence length: 12 weeks
- Forecast horizon: 1 week

**References**:
- Paper: "Spatio-Temporal Graph Convolutional Networks" (Yu et al., 2018)

---

### 3. STConv (Spatio-Temporal Convolution with Attention)

**Architecture**: Uses attention-based spatio-temporal convolution blocks that jointly process spatial and temporal dimensions with learnable attention weights.

**Key Components**:
- 2 STConv blocks with attention mechanisms
- Spatial convolution via Chebyshev polynomials
- Temporal attention over sequences
- Fully connected output layer

**When to Use**:
- When you want the model to automatically learn which spatial neighbors and time steps are most important
- For handling irregular or non-uniform temporal patterns
- When attention mechanisms can provide interpretability

**Hyperparameters**:
```python
{
    'num_nodes': 1811,        # Number of keywords in graph
    'num_features': 14,       # Input features per node
    'hidden_channels': 64,    # Hidden dimension
    'kernel_size': 3,         # Temporal kernel size
    'K': 3                    # Chebyshev polynomial order
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Sequence length: 12 weeks
- Forecast horizon: 1 week

---

### 4. A3TGCN (Attention Temporal Graph Convolutional Network)

**Architecture**: Applies attention mechanisms over temporal sequences on graph-structured data, allowing the model to focus on the most relevant historical time steps.

**Key Components**:
- A3TGCN layer with temporal attention
- Graph convolutional recurrent unit
- Linear output projection

**When to Use**:
- When different historical time steps have varying importance for prediction
- For automatically learning which past weeks are most predictive
- When you want interpretable attention weights showing temporal importance

**Hyperparameters**:
```python
{
    'num_features': 14,       # Input features per node
    'hidden_size': 64,        # Hidden state dimension
    'periods': 12             # Number of time periods (sequence length)
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Sequence length: 12 weeks
- Forecast horizon: 1 week

**References**:
- Paper: "A3T-GCN: Attention Temporal Graph Convolutional Network for Traffic Forecasting" (Bai et al., 2020)

---

### 5. GConvLSTM (Graph Convolutional LSTM)

**Architecture**: Combines graph convolutions with LSTM cells to capture both spatial graph structure and long-term temporal dependencies.

**Key Components**:
- GConvLSTM layer (LSTM with graph convolution)
- Dropout regularization
- Linear output layer

**When to Use**:
- When long-term temporal dependencies are important (e.g., seasonal patterns)
- For modeling sequential dependencies while respecting graph structure
- When you need the memory capabilities of LSTM for time series

**Hyperparameters**:
```python
{
    'num_features': 14,       # Input features per node
    'hidden_size': 64,        # LSTM hidden state size
    'K': 2                    # Number of hops for graph convolution
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Sequence length: 12 weeks
- Forecast horizon: 1 week

---

### 6. MTGNN (Multivariate Time Series Graph Neural Network)

**Architecture**: Advanced model that learns adaptive graph structure while handling multivariate time series using dilated convolutions with multiple temporal scales and mix-hop propagation.

**Key Components**:
- Adaptive adjacency matrix learning (learns optimal graph structure)
- Multi-scale dilated convolutions (captures patterns at different time scales)
- Mix-hop propagation layer
- Skip connections and residual connections

**When to Use**:
- When the optimal graph structure is unknown or should be learned from data
- For capturing multi-scale temporal patterns (short-term and long-term)
- When you want the most flexible and powerful model (at cost of complexity)
- For datasets where predefined edges may not be optimal

**Hyperparameters**:
```python
{
    'num_nodes': 1811,        # Number of nodes in graph
    'num_features': 14,       # Input features per node
    'seq_length': 12,         # Input sequence length
    'horizon': 1,             # Forecast horizon
    'hidden_size': 32,        # Base hidden dimension
    'dropout': 0.3,           # Dropout rate
    # Advanced parameters (see code for full list)
    'kernel_set': [2, 3],     # Set of kernel sizes for dilated convolutions
    'layers': 2,              # Number of layers
    'gcn_depth': 2,           # Depth of graph convolution
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 16

**References**:
- Paper: "Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks" (Wu et al., 2020)

---

### 7. AGCRN (Adaptive Graph Convolutional Recurrent Network)

**Architecture**: Learns adaptive graph structure dynamically while performing recurrent spatio-temporal modeling. Implemented via the Torch Spatiotemporal (tsl) library.

**Key Components**:
- Adaptive graph learning mechanism
- Multi-layer recurrent architecture
- Node embeddings for learning relationships

**When to Use**:
- When graph structure should be learned rather than predefined
- For modeling complex, hidden relationships between keywords
- When you want a balance between adaptivity and recurrent modeling

**Hyperparameters**:
```python
{
    'input_size': 14,         # Input feature dimension
    'output_size': 1,         # Output dimension
    'n_nodes': 1811,          # Number of nodes
    'horizon': 1,             # Forecast horizon
    'hidden_size': 64,        # Hidden state size
    'n_layers': 2             # Number of recurrent layers
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 16
- Sequence length: 12 weeks

**References**:
- Paper: "Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting" (Bai et al., 2020)

---

### 8. Graph WaveNet

**Architecture**: Combines graph convolutions with WaveNet-style dilated causal convolutions to capture multi-scale temporal patterns. Also learns adaptive adjacency matrices. Implemented via the tsl library.

**Key Components**:
- Stacked dilated causal convolutions (exponentially increasing receptive field)
- Adaptive adjacency matrix learning
- Skip connections across layers
- Gated activation functions

**When to Use**:
- For capturing temporal patterns at multiple time scales efficiently
- When you want fast training with parallelizable convolutions (vs. sequential RNNs)
- For modeling both short-term fluctuations and long-term trends

**Hyperparameters**:
```python
{
    'input_size': 14,         # Input feature dimension
    'output_size': 1,         # Output dimension
    'n_nodes': 1811,          # Number of nodes
    'horizon': 1,             # Forecast horizon
    'hidden_size': 64,        # Hidden dimension
    'dropout': 0.3            # Dropout rate
}
```

**Training Configuration**:
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Sequence length: 12 weeks

**References**:
- Paper: "Graph WaveNet for Deep Spatial-Temporal Graph Modeling" (Wu et al., 2019)

---

## Usage Guide

### Basic Usage

```python
from models import get_model, list_models, get_model_config

# List all available models
print(list_models())
# Output: ['DCRNN', 'STGCN', 'STConv', 'A3TGCN', 'GConvLSTM', 'MTGNN', 'AGCRN', 'GraphWaveNet']

# Instantiate a model with default configuration
model = get_model('DCRNN', device='cuda')

# Instantiate with custom parameters
model = get_model('AGCRN', device='cuda', hidden_size=128, n_layers=3)

# Get model configuration
config = get_model_config('DCRNN')
print(config['description'])
print(f"Learning rate: {config['training']['learning_rate']}")
```

### Training Example

```python
import torch
from models import get_model, get_model_config

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_name = 'STGCN'

# Get model and configuration
model = get_model(model_name, device=device)
config = get_model_config(model_name)

# Setup optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=config['training']['learning_rate']
)

# Training loop
model.train()
for epoch in range(config['training']['epochs']):
    for batch in dataloader:
        x, edge_index, edge_weight, y = batch

        # Forward pass
        predictions = model(x, edge_index, edge_weight)

        # Compute loss
        loss = torch.nn.functional.mse_loss(predictions, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Comparing Multiple Models

```python
from models import list_models, get_model, get_model_config

models_to_compare = ['DCRNN', 'STGCN', 'AGCRN', 'GraphWaveNet']
results = {}

for model_name in models_to_compare:
    print(f"\nTraining {model_name}...")

    # Get model and config
    model = get_model(model_name, device='cuda')
    config = get_model_config(model_name)

    # Train model (your training code here)
    metrics = train_and_evaluate(model, config, train_loader, val_loader)

    # Store results
    results[model_name] = metrics

# Compare results
for model_name, metrics in results.items():
    print(f"{model_name}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}")
```

---

## Configuration Management

All model configurations are stored in the `MODEL_CONFIGS` dictionary in `models.py`. Each model has three configuration sections:

### 1. Model Parameters (`params`)
Architecture-specific parameters passed to the model constructor.

### 2. Training Configuration (`training`)
Recommended hyperparameters for training the model:
- `learning_rate`: Optimizer learning rate
- `epochs`: Number of training epochs
- `batch_size`: Batch size for training
- `sequence_length`: Look-back window (for applicable models)
- `forecast_horizon`: Prediction horizon (for applicable models)

### 3. Description
A brief description of the model and its key characteristics.

### Modifying Configurations

You can modify configurations in two ways:

**Option 1: Modify `MODEL_CONFIGS` directly**
```python
from models import MODEL_CONFIGS

# Change default hidden size for DCRNN
MODEL_CONFIGS['DCRNN']['params']['hidden_channels'] = 256
```

**Option 2: Override at instantiation**
```python
# Override parameters when creating model
model = get_model('DCRNN', device='cuda', hidden_channels=256, k_hops=3)
```

### Adding New Models

To add a new model:

1. **Define the model class** in `models.py`
2. **Add configuration** to `MODEL_CONFIGS`:
```python
MODEL_CONFIGS['YourModel'] = {
    'class': YourModelClass,
    'params': {
        'param1': value1,
        'param2': value2,
    },
    'training': {
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 32,
    },
    'description': 'Brief description of your model'
}
```
3. **Update this documentation** with model details

---

## Model Selection Guide

| Model | Complexity | Training Speed | Adaptive Graph | Attention | Best For |
|-------|-----------|----------------|----------------|-----------|----------|
| **DCRNN** | Medium | Slow | No | No | Diffusion processes, sequential modeling |
| **STGCN** | Low | Fast | No | No | Efficient baseline, fixed graph |
| **STConv** | Medium | Medium | No | Yes | Attention-based spatial-temporal modeling |
| **A3TGCN** | Medium | Medium | No | Yes | Temporal attention, interpretability |
| **GConvLSTM** | Medium | Slow | No | No | Long-term dependencies, LSTM benefits |
| **MTGNN** | High | Medium | Yes | No | Multi-scale patterns, unknown graph structure |
| **AGCRN** | High | Medium | Yes | No | Adaptive graph learning, recurrent modeling |
| **GraphWaveNet** | High | Fast | Yes | No | Multi-scale patterns, fast training |

### Quick Recommendations

- **Start simple**: Try **STGCN** or **STConv** first as efficient baselines
- **Unknown graph structure**: Use **MTGNN**, **AGCRN**, or **GraphWaveNet**
- **Interpretability needed**: Use **A3TGCN** or **STConv** for attention weights
- **Long sequences**: Use **GConvLSTM** for strong temporal modeling
- **Best performance** (usually): **MTGNN** or **GraphWaveNet** with adaptive graphs

---

## Requirements

```bash
pip install torch
pip install torch-geometric
pip install torch-geometric-temporal
pip install torch-spatiotemporal  # for AGCRN and GraphWaveNet
```

---

## References

1. Li et al. (2018). "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting"
2. Yu et al. (2018). "Spatio-Temporal Graph Convolutional Networks"
3. Bai et al. (2020). "Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting"
4. Bai et al. (2020). "A3T-GCN: Attention Temporal Graph Convolutional Network for Traffic Forecasting"
5. Wu et al. (2019). "Graph WaveNet for Deep Spatial-Temporal Graph Modeling"
6. Wu et al. (2020). "Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks"

---

**Note**: This documentation is based on the implementation in `other_models.ipynb` and reflects the specific use case of CPC forecasting for advertising keywords. The models can be adapted for other spatio-temporal forecasting tasks by adjusting the input features, graph structure, and configurations.
