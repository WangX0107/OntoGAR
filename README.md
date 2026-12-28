# OntoGAR

Official implementation of **OntoGAR**, an ontology-guided autoregressive framework for protein function prediction combining **OGAD** decoding, **PCRR** retrieval/calibration, and **DIAMOND/AlignmentKNN** fusion.

Run all commands below from the repository root (`OntoGAR_public_release/`) using a new output directory.

## Repository Structure

```text
OntoGAR_public_release/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── model_config.yaml               # Model architecture & inference hyperparameters
│   └── fusion.json                     # Fixed DIAMOND / AlignmentKNN fusion parameters
├── scripts/
│   └── train_OntoGAR.py                # Four-stage / single-stage training entry point
├── src/OntoGAR/
│   ├── alignment.py                    # DIAMOND homology transfer & AlignmentKNN fusion
│   ├── config/                         # OntoGARConfig & fusion.json
│   ├── data/                           # GOTokenizer, Dataset, preprocessing & ontology resources
│   ├── models/
│   │   ├── OntoGAR.py                  # Complete OntoGAR model, loss functions & beam search
│   │   ├── OntoGAR_lightning.py        # PyTorch Lightning training/evaluation wrapper
│   │   └── topology_bias.py
│   ├── modules/
│   │   ├── common.py                   # LayerNorm & ESM-2 ProteinProjection
│   │   ├── ogad.py                     # OGAD decoder blocks & IA-Cos causal attention
│   │   ├── pcrr.py                     # PCRR rFFT pooling, relation-aware GAT & context gate
│   │   └── decoding_cache.py           # Autoregressive KV decoding cache
│   └── utils/                          # GO graph builder, depth sorter, organism mapper & CAFA utils
├── visualization/
│   ├── render_all_figures.py           # One-command reproduction of all 24 manuscript figures
│   ├── common.py                       # Publication export (TIFF >= 300 dpi, PDF, EPS)
│   ├── plot_performance.py             # Overall Fmax / wFmax / Smin / wSmin figure
│   ├── plot_homology.py                # Homology-stratified curves (BP / CC / MF)
│   ├── plot_radar.py                   # Depth & frequency stratified radar plots (600 dpi)
│   ├── plot_radar_homology.py          # Composite Fmax radar + homology wFmax figure (600 dpi)
│   ├── plot_go_cases.py                # 9 GO case DAG figures
│   ├── plot_attention.py               # OGAD attention heatmaps & chord diagrams (350 dpi)
│   ├── plot_pcrr.py                    # PCRR bootstrap & GO revision case panels
│   ├── plot_modules.py                 # Composed OGAD + PCRR 4-panel figure
│   ├── plot_sites.py                   # Rab3 (P25228) 1/2-A4 residue attribution & 3D pocket figure
│   ├── engines/                        # Minimal rendering engines
│   └── fonts/                          # Bundled Arial regular & bold TTF fonts
└── tests/
    ├── test_model_structure.py         # Model, loss & config structure verification
    └── test_figures.py                 # End-to-end verification of all 24 figures (72 files)
```

## 1. Environment Setup

Tested on Ubuntu 22.04 with Python **3.11**, PyTorch **2.7.1+cu126** (CUDA 12.6), PyTorch Lightning **2.5.6**, PyG **2.8.0.post1**, Transformers **4.57.6**, and CAFAeval **1.3.0**. External CLI binaries: **DIAMOND** (alignment fusion), **Graphviz** (`dot`, GO case DAGs), and **poppler-utils** (`pdftops`, EPS export).

```bash
conda create -n ontogar python=3.11 -y
conda activate ontogar
python -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For **figure reproduction only** (CPU, no PyTorch required):

```bash
python -m pip install numpy pandas scipy matplotlib Pillow PyYAML cairosvg
sudo apt-get update && sudo apt-get install -y graphviz poppler-utils libcairo2
```

Verify the environment:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
diamond version
dot -V
```

## 2. Data Preparation

Raw datasets, ontology files (`go-basic.obo`, `IA.txt`), and the pretrained ESM-2 (`esm2_t33_650M_UR50D`) backbone are not bundled in this lightweight public code package. Prepare the standard split layout before training or inference:

- **Raw inputs (`data/`)**: `data/data/{train,val,test}_{seqs.fasta,terms.tsv}`, `data/go-basic.obo`, and `data/IA.txt`.
- **Serialization & ontology resources**: Implemented in `src/OntoGAR/utils/go_term_depth_sorter.py` (shortest-path depth grouping with `LVL` separators), `src/OntoGAR/utils/go_graph_builder.py` (sparse IA-Cos prior $\kappa_{\mathrm{sp}}$ and typed GO graph), `src/OntoGAR/data/tokenizer.py`, and `src/OntoGAR/data/preprocessing_utils.py`.

## 3. Model Training

The complete model (`src/OntoGAR/models/OntoGAR.py`), PyTorch Lightning module (`src/OntoGAR/models/OntoGAR_lightning.py`), loss functions (`calculate_losses`, `masked_autoregressive_cross_entropy`, PCRR retrieval loss), and training entry point (`scripts/train_OntoGAR.py`) are provided. Training follows four sequential stages (`stage1_ogad → stage2a_retrieval → stage2b_calibration → stage3_fusion`). Stage-specific Hydra experiment YAMLs are not included in this public package; supply your own config directory matching `configs/model_config.yaml`:

```bash
# Run all four stages end-to-end with user-supplied stage configs
python scripts/train_OntoGAR.py --all-stages --output runs/train_all --workers 2

# Or run a single stage
python scripts/train_OntoGAR.py --config-path <your_config_dir> --config-name <stage_config>
```

Checkpoints are saved to `<output>/<stage>/{best,last}/`.

## 4. Inference & Evaluation

### 4.1 Native Inference & Beam Search

Model architecture and decoding hyperparameters (`n_layer=8`, `n_head=8`, `n_embd=768`, `graph_reasoning_dim=384`, `beam_size=5`, `max_new_tokens=300`, `length_penalty=0.3`) are recorded in `configs/model_config.yaml`. Autoregressive decoding and beam search are implemented in `OntoGAR.generate` and `OntoGAR.generate_beam_search` (`src/OntoGAR/models/OntoGAR.py`), with KV-cache support in `src/OntoGAR/modules/decoding_cache.py`.

### 4.2 DIAMOND Alignment & Fusion Evaluation

Homology transfer and dynamic AlignmentKNN fusion are implemented in `src/OntoGAR/alignment.py` using the fixed per-aspect fusion parameters in `configs/fusion.json` (also mirrored at `src/OntoGAR/config/fusion.json`). Official CAFA evaluation and score propagation utilities are located in `src/OntoGAR/utils/{cafa_official.py, alignment_cafa.py, prediction_scores.py}`.

### 4.3 Code & Package Verification

```bash
# Verify model, Lightning module, loss functions, and config consistency
python tests/test_model_structure.py
```

## 5. Visualization

All evaluated manuscript results are embedded directly in `visualization/`, requiring no external result files or GPU. Outputs are exported as publication-grade standalone **TIFF (≥ 300 dpi)**, **PDF**, and **EPS** files under `visualization/outputs/submission_figures/`:

```bash
# Reproduce all 24 manuscript figures
python visualization/render_all_figures.py

# Or run an individual figure script (plot_performance | plot_homology | plot_radar | plot_radar_homology | plot_go_cases | plot_attention | plot_pcrr | plot_modules | plot_sites)
python visualization/plot_performance.py

# End-to-end automated figure verification
python tests/test_figures.py
```
