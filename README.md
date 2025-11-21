# Thesis Utils - Spatio-Temporal Graph Neural Networks for CPC Forecasting

A collection of 8 state-of-the-art spatio-temporal graph neural network models for forecasting keyword CPC (Cost Per Click) values in online advertising.

## Overview

This repository contains implementations and utilities for training and comparing different graph neural network architectures on time series data with graph structure. The models predict CPC values one week ahead using 12 weeks of historical data and keyword similarity relationships.

## Models Included

1. **DCRNN** - Diffusion Convolutional Recurrent Neural Network
2. **STGCN** - Spatio-Temporal Graph Convolutional Network
3. **STConv** - Spatio-Temporal Convolution with Attention
4. **A3TGCN** - Attention Temporal Graph Convolutional Network
5. **GConvLSTM** - Graph Convolutional LSTM
6. **MTGNN** - Multivariate Time Series Graph Neural Network
7. **AGCRN** - Adaptive Graph Convolutional Recurrent Network
8. **Graph WaveNet** - Graph WaveNet with Adaptive Adjacency

See [MODELS.md](MODELS.md) for detailed documentation of each model.

## Repository Structure

```
thesis-utils/
├── models.py              # All model implementations and configurations
├── MODELS.md              # Comprehensive model documentation
├── models_testing.ipynb   # Testing notebook (works in Colab & locally)
├── other_models.ipynb     # Original experiments notebook
├── README.md              # This file
└── .gitignore            # Git ignore rules
```

**Note:** The `data/` folder is not included in this repository. See setup instructions below.

## Using with Google Colab

### Step 1: Upload Data to Google Drive

1. Upload your `data/` folder to Google Drive
2. Recommended path: `/MyDrive/thesis-utils/data/`
3. Your data folder should contain:
   ```
   data/
   ├── weekly_aggregated_by_week_keyword.parquet
   └── sebs_keyword_graph_knn/
       ├── edge_index.npy
       ├── edge_weight.npy
       └── keyword_map.json
   ```

### Step 2: Open Notebook in Colab

Option A: **Direct GitHub Link**
1. Go to [Google Colab](https://colab.research.google.com/)
2. Click "GitHub" tab
3. Enter: `YOUR_USERNAME/thesis-utils`
4. Select `models_testing.ipynb`

Option B: **Upload Manually**
1. Download `models_testing.ipynb` from this repo
2. Upload to Google Colab

### Step 3: Run the Cells

1. **Cell 1**: Install dependencies (torch-geometric, torch-geometric-temporal, tsl)
2. **Cell 2**: Mount Google Drive and clone this repository
   - Update the GitHub URL in the cell: `https://github.com/YOUR_USERNAME/thesis-utils.git`
   - Update the Drive path if needed: `/content/drive/MyDrive/thesis-utils`
3. **Cell 3**: Check GPU availability
4. **Cell 4**: Run model tests (3 epochs per model)

The notebook automatically detects if it's running in Colab or locally and adjusts paths accordingly.

## Using Locally

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/thesis-utils.git
cd thesis-utils

# Install dependencies
pip install torch torchvision torchaudio
pip install torch-geometric
pip install torch-geometric-temporal
pip install torch-spatiotemporal
pip install pandas pyarrow numpy
```

### Data Setup

Place your data folder in the repository root:
```
thesis-utils/
├── data/                    # Your data folder here
│   ├── weekly_aggregated_by_week_keyword.parquet
│   └── sebs_keyword_graph_knn/
├── models.py
└── ...
```

### Running the Notebook

```bash
jupyter notebook models_testing.ipynb
```

The notebook will automatically use local paths when not running in Colab.

## Quick Start - Using the Models

```python
from models import get_model, list_models, get_model_config

# List all available models
print(list_models())
# ['DCRNN', 'STGCN', 'STConv', 'A3TGCN', 'GConvLSTM', 'MTGNN', 'AGCRN', 'GraphWaveNet']

# Instantiate a model with default configuration
model = get_model('STGCN', device='cuda')

# Instantiate with custom parameters
model = get_model('AGCRN', device='cuda', hidden_size=128, n_layers=3)

# Get model configuration
config = get_model_config('DCRNN')
print(f"Learning rate: {config['training']['learning_rate']}")
print(f"Description: {config['description']}")
```

## Data Format

### Input Features (14 features per node per timestep)
- `cpc_week` - Current week's CPC
- `impressions_sum` - Total impressions
- `adclicks_sum` - Total ad clicks
- `avg_sim_top25_this_week` - Avg similarity to top 25 keywords
- `avg_sim_top25_last_week` - Avg similarity (previous week)
- `n_sim_this_week` - Number of similar keywords
- `n_sim_last_week` - Number of similar keywords (previous)
- `dev_desktop_pct` - Desktop traffic percentage
- `dev_mobile_pct` - Mobile traffic percentage
- `dev_tablet_pct` - Tablet traffic percentage
- `st_branded_pct` - Branded search percentage
- `st_generic_pct` - Generic search percentage
- `cpc_lag_1` - CPC lagged by 1 week
- `cpc_delta_1` - CPC change from previous week

### Target Variable
- `target_cpc` - Next week's CPC value

### Graph Structure
- **Nodes**: Keywords (~1,811 nodes)
- **Edges**: Similarity-based connections
- **Edge weights**: Similarity scores

## Model Selection Guide

| Use Case | Recommended Models |
|----------|-------------------|
| **Fast baseline** | STGCN, STConv |
| **Unknown graph structure** | MTGNN, AGCRN, GraphWaveNet |
| **Interpretability needed** | A3TGCN, STConv |
| **Long-term dependencies** | GConvLSTM |
| **Best performance** | MTGNN, GraphWaveNet |
| **Diffusion processes** | DCRNN |

## Documentation

- **[MODELS.md](MODELS.md)** - Detailed documentation for all 8 models including:
  - Architecture explanations
  - When to use each model
  - Hyperparameter descriptions
  - Training configurations
  - Academic references
  - Usage examples

## Requirements

- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric
- PyTorch Geometric Temporal
- Torch Spatiotemporal (for AGCRN and GraphWaveNet)
- pandas, numpy, pyarrow

## Troubleshooting

### Colab: "Data folder not found"
- Verify your data is uploaded to the correct Google Drive path
- Update `DRIVE_BASE` in Cell 2 if using a different path
- Make sure you've run the Drive mounting cell

### "Module not found: models"
- In Colab: Make sure Cell 2 (setup) has run successfully
- Locally: Make sure you're in the repository directory

### CUDA out of memory
- Reduce batch size in model configurations
- Use smaller models (reduce `hidden_size` parameter)
- Use CPU instead: `device='cpu'`

## Contributing

This is a research project. Feel free to experiment with different configurations and extend the models!

## License

[Add your license here]

## Citation

If you use these models in your research, please cite the relevant papers listed in [MODELS.md](MODELS.md).

## Contact

[Your contact information]

---

**Note:** Remember to update the GitHub URL (`YOUR_USERNAME/thesis-utils`) in both this README and in the Colab setup cell of `models_testing.ipynb` after creating your repository.
