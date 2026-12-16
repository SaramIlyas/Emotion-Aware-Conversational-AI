# Emotion-Aware Conversational AI

## Project overview

This repository accompanies the bachelor's thesis **Emotion Detection and Adaptive LLM Responses in Conversational AI: A User Study of Perceived Empathy and Trust**, completed at IU International University of Applied Sciences.

The research examines whether using an external emotion classifier to adapt the responses of a large language model (LLM) influences perceived empathy and trust. Two experimental conditions are compared: a non-adaptive baseline using general response instructions and an adaptive condition using additional instructions based on the predicted emotion.

The research consists of a technical evaluation of the emotion classifier and a within-subject user study involving 50 participants. Eight fictional scenarios were used to generate 16 responses prior to the user study.

## Repository structure

```text
Emotion-Aware-Conversational-AI/
├── response_generation.py
├── classifier_evaluation.py
├── threshold_validation.py
├── confusion_matrix.py
├── statistical_analysis.py
├── Results/
├── figures_final/
├── requirements.txt
├── .gitignore
└── README.md
```

| File or directory | Description |
| --- | --- |
| `response_generation.py` | Classifies the eight experimental messages and generates baseline and adaptive responses. |
| `classifier_evaluation.py` | Evaluates the classifier on the official GoEmotions test split, including the standard multi-label evaluation, restricted four-category evaluation and classification diagnostics. |
| `threshold_validation.py` | Compares the original decision rule with alternative minimum score thresholds using the GoEmotions validation split. |
| `confusion_matrix.py` | Generates the confusion matrix figure for the restricted four-category evaluation. |
| `statistical_analysis.py` | Performs participant selection, data preparation, descriptive and inferential statistical analyses, internal consistency calculations and figure generation. |
| `Results/` | CSV outputs from the technical classifier evaluation and threshold comparison. |
| `figures_final/` | Confusion matrix and statistical figures used in the thesis. |
| `requirements.txt` | Python package versions used for the implementation and analysis. |

## Installation and setup

Python and an internet connection are required to install dependencies and retrieve the pre-trained classifier and GoEmotions dataset. Ollama must be installed separately to generate LLM responses locally.

Run the following commands from the repository directory. On Windows, a new virtual environment can be created as follows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install Ollama from <https://ollama.com/> and retrieve the language model:

```bash
ollama pull qwen3.5:9b-q4_K_M
```

Ensure that Ollama is running and accessible at `http://localhost:11434` before executing the response-generation script. Ollama is not required for the classifier evaluation or statistical analysis.

## Model configuration

| Parameter | Configuration |
| --- | --- |
| Emotion classifier | `SamLowe/roberta-base-go_emotions` |
| Target categories | Anger, fear, sadness and neutral |
| Decision rule | Highest classification score among the four target categories, without a minimum threshold |
| Language model | Qwen3.5-9B |
| Ollama model identifier | `qwen3.5:9b-q4_K_M` |
| Temperature | 0 |
| Seed | 42 |
| Maximum generated tokens | 300 |
| Thinking mode | Disabled |
| Target response length | Approximately 80–120 words |

Both models are used without additional fine-tuning. The standard multi-label classifier evaluation uses a threshold of 0.50; this threshold is not applied to the final restricted decision rule.

## Execution

### 1. Response generation

```bash
python response_generation.py
```

The script prints the classifier outputs and both generated responses for each of the eight experimental scenarios.

### 2. Technical classifier evaluation

```bash
python classifier_evaluation.py
```

The script evaluates the classifier using the official GoEmotions test split and calculates the performance metrics, majority-class baseline, confusion matrix and additional diagnostics. The final restricted evaluation only includes samples with exactly one reference label belonging to the four selected categories.

### 3. Threshold validation

```bash
python threshold_validation.py
```

The script compares the original decision rule with thresholds of 0.30, 0.40, 0.50 and 0.60 using the filtered GoEmotions validation split.

### 4. Confusion matrix

```bash
python confusion_matrix.py
```

This produces the confusion matrix figure. Run the technical classifier evaluation first if regenerating the evaluation outputs.

### 5. Statistical analysis

```bash
python statistical_analysis.py
```

The original SoSci Survey Excel export is required for this step. When prompted, enter the path to the dataset stored locally outside the repository. The script selects the first 50 eligible participants using the recorded `LASTDATA` timestamp as an approximation of completion order, with the case number used to resolve ties.

The analysis includes descriptive statistics, Cronbach's alpha, paired-samples t-tests with Holm correction, Cohen's d_z, bootstrap confidence intervals, mixed-effects models and an empathy sensitivity analysis excluding neutral scenarios.

## Data availability and privacy

The GoEmotions dataset and pre-trained emotion classifier are publicly available:

- Dataset: <https://huggingface.co/datasets/google-research-datasets/go_emotions>
- Classifier: <https://huggingface.co/SamLowe/roberta-base-go_emotions>

The original questionnaire dataset and individual qualitative feedback are not included in the repository for data protection reasons. Consequently, the user study analysis cannot be rerun without the original dataset. Any access to the research data is subject to the study's data protection and retention requirements.

## Reproducibility

The repository documents the implementation and evaluation procedures used in the thesis. The experimental messages, system prompts and original generated responses are documented in the thesis appendices. Despite fixed generation parameters, regenerating the responses on a different hardware or software environment may not produce identical text. The user study was conducted using fixed, pre-generated responses rather than live interactions with the system.
