LLM Document Classification

This project evaluates different Large Language Models (LLMs) on their ability to classify technical support documents into eight predefined categories.

The models run locally using Ollama, and their performance is compared using accuracy, precision, recall, and F1-score.

Getting Started

Follow the steps below to download and run the project on your computer.

1. Download the Project

Open a terminal (Command Prompt or PowerShell on Windows). Can also open terminal in an IDE like VSCode.

Clone the GitHub repository into local folder:

git clone https://github.com/HSIDMQP/MQP-open-source-pipeline.git

2. Install Python Dependencies

Make sure Python is installed on your computer.

Install the required libraries by running:

pip install -r requirements.txt

3. Install Ollama

Download and install Ollama:

https://ollama.com/

Once installed, open a terminal and download the required models:

ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull gemma4:12b
ollama pull phi4:latest

Wait for the downloads to finish before proceeding.

Make sure Ollama is running on your computer.

Run the following to see your downloaded modles:

ollama list 

4. Run the Classification Program

In your terminal, make sure you are still inside the project folder.

Run:

python main.py

5. Select Your Dataset

When the program starts, it displays the available datasets.

You can choose:

Enter a number to select one dataset.
Enter multiple numbers separated by commas to select several datasets.
Enter 0 to process all available datasets.

The program will then automatically classify the documents using all five configured models.

6. View the Results

Once the experiments are complete, open the results folder in the project directory.

The program automatically saves:

classification_results.csv – Original dataset with the predicted categories.
model_metrics.csv – Accuracy, precision, recall, and F1-score.
classification_report.csv – Detailed evaluation for each category.
confusion_matrices.json – Confusion matrix for each model.
overall_comparison.csv – Combined results from all models and experiment runs.

Each new experiment is saved in a separate run folder, so previous results are not overwritten.

Note: The datasets are already included in the GitHub repository. You do not need to download or prepare them separately.