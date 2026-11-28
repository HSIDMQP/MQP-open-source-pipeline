
# LLM Document Classification

**Evaluating Large Language Models for Automated Technical Support Document Classification**

This project evaluates the performance of five locally running Large Language Models (LLMs) on their ability to classify technical support documents into eight predefined categories.

Using [Ollama](https://ollama.com/), each model processes the same datasets, and its classification performance is evaluated using accuracy, precision, recall, and F1-score.

---

## Project Overview

- **Objective:** Evaluate and compare LLM performance on technical support document classification.
- **Models:** Qwen3, Llama 3.1, Mistral, Gemma 4, and Phi-4.
- **Classification Tasks:** Eight predefined document categories.
- **Execution:** Local inference using Ollama.
- **Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrices.

## Models Evaluated

| Model | Version |
|---|---|
| Qwen3 | `qwen3:8b` |
| Llama 3.1 | `llama3.1:8b` |
| Mistral | `mistral:7b` |
| Gemma 4 | `gemma4:12b` |
| Phi-4 | `phi4:latest` |

---

## Getting Started

Follow these instructions to download, install, and run the project locally.

### 1. Clone the Repository

Open a terminal (Command Prompt, PowerShell, or VS Code terminal) and run:

```bash
git clone https://github.com/HSIDMQP/MQP-open-source-pipeline.git
```

Navigate into the project directory:

```bash
cd MQP-open-source-pipeline
```

### 2. Install Python Dependencies

Make sure Python is installed on your computer.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 3. Install Ollama

Download and install Ollama:

https://ollama.com/

Once installed, download the five required models:

```bash
ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull gemma4:12b
ollama pull phi4:latest
```

**Note:** Model downloads may take some time depending on your internet connection and available storage.

Make sure Ollama is running before proceeding.

To verify that the models have been downloaded successfully, run:

```bash
ollama list
```

### 4. Run the Classification Program

From the project directory, execute:

```bash
python main.py
```

### 5. Select Your Dataset

When the program starts, it displays the available datasets.

You can choose which datasets to process:

| Input | Action |
|---|---|
| `1`, `2`, etc. | Select a single dataset |
| `1,2,3` | Select multiple datasets |
| `0` | Process all available datasets |

The program automatically runs the classification experiments using all five configured models on the selected datasets.

### 6. View the Results

Once the experiments are complete, navigate to the `results` folder in the project directory.

The program automatically generates the following output files:

| File | Description |
|---|---|
| `classification_results.csv` | Original dataset with predicted categories |
| `model_metrics.csv` | Accuracy, precision, recall, and F1-score for each model |
| `classification_report.csv` | Detailed classification performance for each category |
| `confusion_matrices.json` | Confusion matrix data for each model |
| `overall_comparison.csv` | Combined comparison across models and experiment runs |

**Experiment Management:** Each experiment is saved in a separate run folder, ensuring that previous results are preserved and not overwritten.

---

## Project Workflow

The classification pipeline follows this general workflow:

```mermaid
flowchart TD
    A[Input Datasets] --> B[Classification Pipeline]

    B --> C1[Qwen3 8B]
    B --> C2[Llama 3.1 8B]
    B --> C3[Mistral 7B]
    B --> C4[Gemma 4 12B]
    B --> C5[Phi-4]

    C1 --> D[Performance Evaluation]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D

    D --> E[Model Comparison]
    E --> F[CSV Reports]
    E --> G[Confusion Matrices]
```

---

## Datasets

All datasets are included in the GitHub repository.

**No additional downloads or dataset preparation are required.**

## Evaluation Metrics

The project uses four standard classification metrics to evaluate model performance:

- **Accuracy:** Measures the overall proportion of correctly classified documents.
- **Precision:** Measures how many documents predicted in a category actually belong to that category.
- **Recall:** Measures how many documents belonging to a category were correctly identified.
- **F1-Score:** Combines precision and recall into a single metric using their harmonic mean.

Confusion matrices are also generated to provide a more detailed view of each model's classification performance.

## Technologies Used

- Python
- Ollama
- Large Language Models (LLMs)
- Pandas
- Scikit-learn
- CSV and JSON

---

## Experiment Results

Model performance can be compared using the generated evaluation metrics.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Qwen3 8B | TBD | TBD | TBD | TBD |
| Llama 3.1 8B | TBD | TBD | TBD | TBD |
| Mistral 7B | TBD | TBD | TBD | TBD |
| Gemma 4 12B | TBD | TBD | TBD | TBD |
| Phi-4 | TBD | TBD | TBD | TBD |

*Replace TBD with actual experimental results once available.*

---

## Notes

- All models run locally through Ollama.
- An internet connection is required initially to download the models and dependencies.
- The datasets are already included in the repository.
- Each experiment generates a separate results folder to preserve previous runs.

---

**Developed as part of an MQP research project evaluating the effectiveness of open-source Large Language Models for technical support document classification.**
