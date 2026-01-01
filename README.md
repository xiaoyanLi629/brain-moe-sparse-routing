# Do Foundation Models Think Like Efficient Brains?

**CogSci 2026 Submission**

*Investigating Sparse Routing Mechanisms in Biological and Artificial Intelligence*

---

## 🎯 Research Question

> **Do foundation models achieve efficiency through the same computational principles as efficient biological brains?**

Foundation models—large-scale AI systems like GPT, LLaMA, and Switch Transformer—have revolutionized artificial intelligence. A key architectural innovation enabling their scalability is the **Mixture of Experts (MoE)** design, which achieves computational efficiency through **sparse routing**: selectively activating only a subset of model parameters for each input.

This sparse activation principle mirrors the **neural efficiency hypothesis** in cognitive neuroscience, which proposes that efficient biological brains accomplish cognitive tasks with sparser, more selective neural engagement.

This project systematically investigates whether these parallels reflect convergent computational solutions—or fundamentally different efficiency strategies.

---

## 🔬 The Sparse Routing Efficiency Framework

We propose a unified theoretical framework generating testable predictions for both biological and artificial systems:

> **Efficient information processing systems should exhibit sparse, specialized, and consistent routing of information through their computational architecture.**

### Predictions for Both Systems

| Prediction Class | Brain Manifestation | Foundation Model Manifestation |
|-----------------|---------------------|-------------------------------|
| **Sparse Activation** | Focal engagement of task-relevant regions | Uneven expert utilization |
| **Specialized Routing** | Task-specific neural circuits | Category-specific expert activation |
| **Consistent Architecture** | Stable activation patterns across tasks | Stable input-expert mappings |

---

## 📊 Key Findings

### Biological Neural Networks ✅

| Hypothesis | Prediction | Result | Evidence |
|------------|------------|--------|----------|
| **H1** | Efficient brains show sparser activation | ✅ **Supported** | d = 0.41, p = .018 |
| **H2** | Tasks activate specialized circuits | ✅ **Supported** | Selectivity = 0.997 |
| **H3** | Efficient brains show consistent routing | ✅ **Supported** | d = 0.67, p = .002 |
| **H4** | Efficient brains have higher modularity | ❌ **Reversed** | d = -1.13, p = .028 |

**Key Discovery:** Efficient brains favor **integration over segregation**—they show *lower* modularity, suggesting flexible cross-module communication rather than strict functional separation.

### Foundation Models ❌

| Hypothesis | Prediction | Result | Evidence |
|------------|------------|--------|----------|
| **H5** | Models show aggregate sparsity | ❌ **Not Supported** | Gini = 0.07-0.24 |
| **H6** | Experts specialize for input types | ❌ **Not Supported** | Specialization = 0.24 |
| **H7** | Brain-model routing similarity | ❌ **Not Supported** | r = 0.18, p = .22 |

**Key Discovery:** Foundation models achieve efficiency through **load-balanced distributed processing** rather than specialized sparse routing. The brain is **2.6× more sparse** than the average MoE model tested.

---

## 🧠 Brain vs Foundation Model Comparison

| Dimension | Brain | Foundation Models | Ratio |
|-----------|-------|-------------------|-------|
| **Sparsity (Gini)** | 0.458 | 0.07-0.24 (mean: 0.18) | 2.6× |
| **Specialization** | 0.997 | 0.242 | 4.1× |
| **Routing Strategy** | Specialized circuits | Load-balanced experts | Different |
| **Efficiency Mechanism** | Sparse + Integration | Distributed + Uniform | Divergent |

---

## 🔧 Foundation Models Analyzed

| Model | Organization | Experts | Routing | Gini | Effective Experts |
|-------|--------------|---------|---------|------|-------------------|
| **Switch Transformer (base-8)** | Google | 8 | Top-1 | 0.244 | 6.9 / 8 |
| **Qwen1.5-MoE-A2.7B** | Alibaba | 60 (+shared) | Top-4 | 0.070 | 58.2 / 60 |
| **DeepSeek-MoE-16B-base** | DeepSeek | 64 (+2 shared) | Top-6 | 0.215 | 54.6 / 64 |

All three architectures showed near-uniform expert usage (tested with RACE, SST-2, GSM8K, SNLI datasets), confirming that current foundation model training objectives prioritize load balancing over specialization.

---

## 📈 Analysis Pipeline

```
Stage 1: Multi-Task Activation Extraction (Brain)
    ↓
Stage 2: Sparsity Analysis (Brain)
    ↓
Stage 3: Routing Pattern Analysis (Brain)
    ↓
Stage 4: Functional Modularity Analysis (Brain)
    ↓
Stage 5: Foundation Model Analysis (Single Model)
    ↓
Stage 5b: Multi-Model Foundation Model Analysis
    ↓
Stage 6: Cross-Domain Comparison
    ↓
Stage 7: Advanced Visualization
```

---

## 📁 Project Structure

```
project_2/
├── configs/
│   └── config.py                    # Configuration & paths
├── scripts/
│   ├── s01_multi_task_extraction.py # Brain activation extraction
│   ├── s02_sparsity_analysis.py     # Sparsity quantification
│   ├── s03_routing_patterns.py      # Routing pattern analysis
│   ├── s04_functional_modularity.py # Network modularity
│   ├── s05_moe_analysis.py          # Single model analysis
│   ├── s05b_multi_moe_analysis.py   # Multi-model comparison
│   ├── s06_cross_domain_comparison.py # Brain-model comparison
│   └── s07_advanced_visualization.py  # Publication figures
├── results/
│   └── run_YYYYMMDD_HHMMSS/         # Timestamped results
│       ├── neuroscience/            # Brain analysis
│       ├── moe_analysis/            # Model analysis
│       ├── comparison/              # Cross-domain
│       └── figures/                 # Visualizations
├── run_full_pipeline.py             # Main pipeline
├── MANUSCRIPT_COGSCI2026.md         # Manuscript draft
├── PROJECT_DESIGN.md                # Design document
└── README.md                        # This file
```

---

## 🖼️ Key Visualizations

### Brain Analysis

| Figure | Description | Hypothesis |
|--------|-------------|------------|
| Fig 1 | Multi-Task Activation Heatmap | H2 |
| Fig 2 | Sparsity Radar Chart | H1 |
| Fig H1 | Glass Brain Efficiency Comparison | H1 |
| Fig 4 | Modularity Reversal | H4 |
| Fig 8 | Routing Entropy Map | H3 |

### Foundation Model Analysis

| Figure | Description | Hypothesis |
|--------|-------------|------------|
| Fig 5 | Expert Activation Distribution | H5 |
| Fig 6 | Input-Expert Sankey Diagram | H6 |
| Multi-MoE 1-4 | Cross-Architecture Comparison | H5, H6 |

### Cross-Domain Comparison

| Figure | Description | Hypothesis |
|--------|-------------|------------|
| Fig 9 | Brain-Model Sparsity | H7 |
| Fig 12 | Specialization Radar | H7 |
| Multi-MoE Brain | Comprehensive Comparison | H7 |

---

## 🚀 Quick Start

### Run Complete Pipeline

```bash
cd project_2
python run_full_pipeline.py
```

### Run Specific Stages

```bash
python run_full_pipeline.py --stages 1 2 3    # Brain analysis only
python run_full_pipeline.py --stages 5 5b 6   # Model analysis only
python run_full_pipeline.py --skip-moe        # Skip model analysis
```

---

## 📋 Requirements

```bash
pip install -r requirements.txt
```

### Key Dependencies
- **Neuroimaging:** nibabel, nilearn, scipy
- **Foundation Models:** torch, transformers, accelerate
- **Visualization:** matplotlib, seaborn, plotly
- **Statistics:** statsmodels, pandas, numpy

### Hardware
- GPU: 8GB+ VRAM (for foundation model analysis)
- RAM: 32GB+
- Storage: 50GB+
---

## 🎓 Implications

### For AI Development
- Current load-balancing objectives suppress brain-like specialization
- Metabolic-inspired training constraints could promote sparse routing
- Hybrid architectures might combine efficiency advantages of both systems

### For Cognitive Science
- Confirms neural efficiency through sparse activation
- Challenges traditional modularity-efficiency association
- Reveals integration as key to efficient cognition

---

*Version: 1.0*
