<div align="center">

# Do Foundation Models Think Like Efficient Brains?

**Comparing sparse routing in task-fMRI activation of the human cortex and in six mixture-of-experts language models**

[![Status](https://img.shields.io/badge/manuscript-under_review-1f4e79)](#status)
[![Python](https://img.shields.io/badge/Python-PyTorch-3776ab)](#running-the-code)
[![Data](https://img.shields.io/badge/data-HCP_task_fMRI-4c566a)](DATA_USE.md)

[![Project page](https://img.shields.io/badge/Project_page-lixiaoyan629.com-0b1220?style=for-the-badge)](https://lixiaoyan629.com/projects/moe/)

<br>

<picture>
  <source srcset="docs/assets/hero.webp" type="image/webp">
  <img src="docs/assets/hero.gif" alt="Animated explainer in five steps, built on one sentence, A person on a horse jumps over a broken down airplane. Steps one to four follow the sentence through the router of Switch Transformer base-8: its sixteen tokens, the eight probabilities that the router of the first sparse layer gives to each token, the counts of the twelve sparse layers, and the Gini coefficient of the counts of this one sentence. Step five shows the counts of the same sentence in the six models, each with its own tokenizer, beside the 360 areas of the cortical atlas, and ends with the line: results will be reported with the paper." width="720">
</picture>

<sub>How the study measures routing, followed through one sentence. Steps one to four use the actual router of google/switch-base-8; the index in step four belongs to this one sentence and is not a result of the study. No value computed on brain data is shown, and the page quotes no results.</sub>

<sub>The <a href="https://lixiaoyan629.com/projects/moe/">project page</a> has the same explanation with two interactive figures, one that sets a single text beside the six models and one that follows the router of Switch-8 token by token.</sub>

</div>

## Status

The manuscript is under review at *Tsinghua Science and Technology*. This repository contains the analysis code. The README describes the question and the design of the study and quotes no results; they will be reported with the paper. The brain data are not distributed here, and [DATA_USE.md](DATA_USE.md) states the terms under which they are used.

## Contents

- [The question](#the-question)
- [Data and design](#data-and-design)
- [What the router does and how selections are counted](#what-the-router-does-and-how-selections-are-counted)
- [Measures](#measures)
- [What the comparison can and cannot show](#what-the-comparison-can-and-cannot-show)
- [Repository layout](#repository-layout)
- [Running the code](#running-the-code)
- [Data use](#data-use)
- [Licence and citation](#licence-and-citation)

## The question

Mixture-of-experts (MoE) language models contain many expert sub-networks and a router that sends each token to only a few of them. In cognitive neuroscience, the neural efficiency hypothesis proposes that a brain which performs a task efficiently does so with sparser, more selective activity. Both ideas describe a system that does its work with a small part of itself at a time. The project asks whether the resemblance holds when the two systems are described with the same index of unevenness.

The working assumption is stated as a framework: an efficient information-processing system should show sparsity, which means that it activates a small part of its computational units, and specialisation, which means that its units differ in what they do. The framework reads the two properties in each system as follows.

| Property | In the cortex | In an MoE model |
|---|---|---|
| Sparsity | Activation concentrated in a few areas | Selections concentrated in a few experts |
| Specialisation | Different tasks engage different areas | Different experts receive different kinds of text |

Three questions follow. How does the cortex route information across cognitive tasks: how concentrated is the activation, and does it differ from task to task? How do MoE models route: is expert use uneven when it is counted over many tokens, and do individual experts specialise for different kinds of input? And do the two arrive at the same structure?

## Data and design

**Brain data.** Task fMRI from the Human Connectome Project (HCP) Young Adult study: 100 participants and seven tasks (working memory, motor, language, social cognition, relational processing, emotion and gambling). The cortex is divided into 360 areas, 180 in each hemisphere, with the HCP-MMP1.0 atlas of Glasser and colleagues (2016). `scripts/s01_multi_task_extraction.py` assigns each grayordinate of the CIFTI files to an area with the parcel index file of the Cole lab release, averages the time series within each area, fits a general linear model with one regressor for each event file (convolved with a haemodynamic response function), and forms for each task a contrast between the conditions listed in `TASK_CONTRASTS` in `configs/config.py`. The 360 values of a map are standardised before the index is taken. This gives one value for each of the 360 areas, for each task and each participant.

**Texts.** Seven kinds of text are drawn from four public data sets, and each kind is paired with one fMRI task by the content of its texts (`MOE_CONFIG['input_categories']` in `configs/config.py`). Where a data set is not organised by kind, texts are selected by keyword (`load_samples_from_huggingface` in `scripts/s05b_multi_moe_analysis.py`); passages of RACE are cut to their first 500 characters. Up to 50 texts of each kind are passed through each model, which gives 318 sequences per model: six kinds with 50 texts and the 18 texts that the keyword selection finds for risk and decision.

| fMRI task | Kind of text | Text source | Texts |
|---|---|---|---|
| Working memory | Mathematical | GSM8K | 50 |
| Motor | Procedural | RACE | 50 |
| Language | Narrative | RACE | 50 |
| Social cognition | Social | SNLI | 50 |
| Relational processing | Scientific | RACE | 50 |
| Emotion | Emotional | SST-2 | 50 |
| Gambling | Risk and decision | SNLI | 18 |

**Models.** Six openly available MoE language models, which differ in the number of experts in a layer and in how many of them process each token (`MOE_MODELS` in `scripts/s05b_multi_moe_analysis.py`).

| Model | Hugging Face id | Experts per layer | Experts per token |
|---|---|---|---|
| Switch Transformer base-8 | `google/switch-base-8` | 8 | 1 |
| Mixtral-8x7B | `mistralai/Mixtral-8x7B-v0.1` | 8 | 2 |
| Phi-3.5-MoE | `microsoft/Phi-3.5-MoE-instruct` | 16 | 2 |
| Qwen1.5-MoE-A2.7B | `Qwen/Qwen1.5-MoE-A2.7B` | 60 | 4 |
| DeepSeek-MoE-16B-base | `deepseek-ai/deepseek-moe-16b-base` | 64 | 6 |
| OLMoE | `allenai/OLMoE-1B-7B-0125-Instruct` | 64 | 8 |

Qwen1.5-MoE and DeepSeek-MoE also have shared experts, which process every token and are not counted in the table.

## What the router does and how selections are counted

In a sparse layer of a MoE model, a router replaces the single feed-forward layer by a choice among experts. The router is one linear map from the vector of a token to one score for each expert; the scores are turned into probabilities, and the token goes to the expert or experts with the largest ones. The animation below follows one token through the router of Switch Transformer base-8, the smallest of the six models, where every token goes to one expert.

<div align="center">
<picture>
  <source srcset="docs/assets/router.webp" type="image/webp">
  <img src="docs/assets/router.gif" alt="Animation in three steps. Scores: the vector of one token enters router.classifier, a linear map from 768 to 8 numbers, and eight scores come out; a table lists the eight scores and the eight probabilities after the softmax, with the largest marked. Dispatch: the tokens of the sentence are joined by lines to the experts of sparse layer 1 that each of them chose. Experts per token: six rows of cells show, for each model, how many of its experts a token uses." width="640">
</picture>

<sub>The router of one sparse layer. Module names and tensor sizes are read from the model code and checkpoint; the scores, probabilities and choices are the actual outputs of the model for the sentence of the first animation. The last step shows how many experts each model has and how many a token uses, not which.</sub>
</div>

The study counts, for each layer that has a router, how many tokens each expert received. The result for one text is a table with a row for each layer and a column for each expert. The tables of the texts of one kind can be added cell by cell, and the index of unevenness is taken from such counts (`scripts/s13_persample_routing.py` stores the table of each text, `scripts/s05b_multi_moe_analysis.py` the sums).

<div align="center">
<picture>
  <source srcset="docs/assets/counts.webp" type="image/webp">
  <img src="docs/assets/counts.gif" alt="Animation in three steps. One layer: the tokens of the sentence fall one by one into the column of the expert they chose in sparse layer 1 of Switch-8, and the counts below the columns add up to the number of tokens. Experts per token: for each of the six models, a bar chart of the counts of the first sparse layer for the same sentence. Several texts: the layer by expert tables of three texts are added cell by cell into one table." width="640">
</picture>

<sub>How selections are counted. Each model has its own tokenizer, so the number of tokens of one sentence differs between models.</sub>
</div>

## Measures

Both sides are summarised with the Gini coefficient, an index of unevenness that is 0 when all units have the same value and approaches 1 when a single unit holds everything. With the values sorted in ascending order, x<sub>1</sub> ≤ … ≤ x<sub>n</sub>, the code computes (`compute_gini_coefficient` in `configs/config.py`)

```
G = 2 * sum(i * x_i) / (n * sum(x_i)) - (n + 1) / n
```

Geometrically, G is the area between the curve of running shares (the Lorenz curve) and the line of equality, divided by the area under that line.

- **Cortex** (`scripts/s02_sparsity_analysis.py`, `scripts/s08_revision_analysis.py`): the index is taken over the absolute standardised activation of the 360 areas of one map, so there is one index for each participant and task, and the group is described by the mean over participants with a bootstrap interval.
- **Models** (`scripts/s05b_multi_moe_analysis.py`, `scripts/s09_layerwise_specialization.py`): the index is the Gini coefficient of the share of selections that each expert received, counted over all texts, for all sparse layers together and for each layer separately.

One property of the index matters especially for a router. Sending each token to k of N experts is sparse for every single token, but the index over many tokens can still be close to 0, because different tokens can go to different experts. Only if a model always used the same k experts would its index reach 1 − k/N.

## What the comparison can and cannot show

- The two indices are computed on different quantities. On the cortical side the index describes how unevenly the strength of activation is distributed over 360 areas within one task map. On the model side it describes how unevenly selections are distributed over 8, 16, 60 or 64 experts. The formula is the same, but the comparison is one of two descriptions and not a calibrated measurement on one scale. `scripts/s14_cheap_analyses.py` repeats the cortical index on random subsets of areas of the sizes 8, 16, 60 and 64 to separate the effect of the number of units from the rest.
- Task activation averaged within 360 areas and summarised over participants is a coarse description of the brain. It does not show individual neurons, and it does not show how activity is routed from moment to moment.
- The pairing of a task with a kind of text is an analogy of content, not of function.
- The brain data come from 100 participants of one data set, and the texts from four public data sets.

## Repository layout

```
configs/
  config.py                        paths, tasks and their contrasts, models, kinds of text, parameters, the Gini function
scripts/
  s01_multi_task_extraction.py     stage 1: activation maps of the 360 areas from HCP task fMRI
  s02_sparsity_analysis.py         stage 2: sparsity measures of the maps
  s03_routing_patterns.py          stage 3: activation by network across tasks
  s04_functional_modularity.py     stage 4: functional modularity
  s05b_multi_moe_analysis.py       stage 5: expert counts of the six MoE models
  s06_cross_domain_comparison.py   stage 6: cortex and model summaries side by side
  s07_advanced_visualization.py    stage 7: figures
  s08_revision_analysis.py         group-level description of the cortex, and the models ordered by experts per token
  s09_layerwise_specialization.py  routing concentration and selectivity for each sparse layer
  s10_build_composites.py          figures of the model side and of the comparison from the result files
  s11_build_figure1.py             figures of the cortical side
  s12_build_figure3.py             figure of the layer-resolved analysis
  s13_persample_routing.py         one table of expert counts for each text and model
  s14_cheap_analyses.py            split-half reliability of the cortex, index on subsets of areas, size-corrected selectivity
  s15_moe_splithalf.py             split-half reliability of the model side from the per-text tables
  compute_demographics.py          demographic summary of the analysis sample from the HCP behavioural file
  create_h1_glass_brain.py         an additional glass-brain figure
  figstyle.py                      shared figure style
tools/
  download_hcp.py                  downloads HCP task fMRI for a list of participants
  download_atlas.py                downloads the area index file and the network partition
  build_behavioral_validation.py   builds a table of task performance from the HCP event statistics
  build_vertical_glassbrain.py     glass-brain composite of the seven tasks
run_full_pipeline.py               runs stages 1 to 7
download_models.py                 downloads four of the six model checkpoints
requirements.txt
DATA_USE.md                        terms of use of the HCP data
docs/assets/                       images of this README
```

## Running the code

```bash
pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt`. The runs of the study used torch 2.10.0 and transformers 5.2.0.

Each stage is a script with its own entry point; `run_full_pipeline.py` runs stages 1 to 7 in order and puts them in one results folder:

```bash
python run_full_pipeline.py              # stages 1 to 7
python run_full_pipeline.py --stage 1 2  # chosen stages
python run_full_pipeline.py --skip-moe   # the stages that do not need the models
```

The scripts `s08` to `s15` are run separately after the stages they read from. They take the results folder from `PROJECT2_RUN_TIMESTAMP` or, for `s13`, `s14` and `s15`, from `RUN_DIR`, and `s10`, `s11` and `s12` have the folder name at the top of the file. Outputs are written to `results/run_<timestamp>/`, which is not under version control.

Points to know before running:

- **Paths.** `configs/config.py` takes the data folder from the environment variable `HCP_DATA_ROOT` and otherwise uses `data/` in this repository, with `data/<participant id>/MNINonLinear/Results/tfMRI_<TASK>_<LR|RL>/…` and `data/_atlas/`. `tools/download_hcp.py` reads the participants to download from a file `subjects.txt` that you write; the list is not distributed.
- **fMRI data.** The HCP task-fMRI files (CIFTI time series and event files) have to be obtained from the [Human Connectome Project](https://www.humanconnectome.org/study/hcp-young-adult) under its open access data use terms; see [DATA_USE.md](DATA_USE.md). `tools/download_atlas.py` fetches the area index file and the network partition of the [ColeAnticevicNetPartition](https://github.com/ColeLab/ColeAnticevicNetPartition) release; see that repository for its terms.
- **Models and texts.** Stage 5 loads the models from `models/huggingface_cache` and downloads the four text data sets from Hugging Face. `download_models.py` fetches Qwen1.5-MoE, DeepSeek-MoE, OLMoE and Mixtral; Switch Transformer base-8 and Phi-3.5-MoE (expected in `models/phi_ms`) are downloaded separately, for example with `huggingface-cli download`. `s05b_multi_moe_analysis.py` (the constant `HF_MIRROR`) and `download_models.py` (`HF_ENDPOINT`) point to a Hugging Face mirror; change them to use huggingface.co.
- **Hardware.** The code was run on a card with 96 GB of memory. Switch is loaded in float32, Qwen, DeepSeek and OLMoE in half precision, and Mixtral and Phi in 4-bit with the router kept in full precision; `trust_remote_code=True` is used for the models that need it. Qwen1.5-MoE and DeepSeek-MoE have about 14 and 16 billion parameters, roughly 29 and 32 GB of weights in half precision.
- **Stages 6 and 7** read three files in `moe_analysis/` (`moe_analysis.json`, `category_expert_matrix.pkl`, `expert_specialization.json`) that are written by a single-model script which is not part of this repository.

## Data use

The brain analyses use the open-access data of the Human Connectome Project Young Adult study. The data themselves are not distributed here. [DATA_USE.md](DATA_USE.md) gives the terms, the acknowledgement that the data providers ask for, and the statement that no restricted data were used.

## Licence and citation

No licence has been chosen for this repository yet. The manuscript is under review; until it is published, please cite the repository:

```
Xiaoyan Li et al. Do Foundation Models Think Like Efficient Brains? Comparing Sparse Routing Mechanisms
in Biological and Artificial Intelligence. Code repository, https://github.com/xiaoyanLi629/brain-moe-sparse-routing
```
