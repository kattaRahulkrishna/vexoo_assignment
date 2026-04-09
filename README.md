# Vexoo Labs AI Engineer Assignment

This repository contains the implementation for the Vexoo Labs AI Engineer Assignment, showcasing a modular Knowledge Pyramid ingestion system, and a script for fine-tuning LLaMA 3.2 1B via LoRA on the GSM8K dataset.

## Project Structure
- `ingestion.py`: Contains the 2-page Sliding Window logic and the `KnowledgePyramid` class with mock summarization/keyword extraction and TF-IDF retrieval system.
- `train.py`: Contains the mock training loop script designed for downloading `openai/gsm8k`, integrating `Llama-3.2-1B`, configuring LoRA (`peft`), and structuring the evaluation loop.
- `report.pdf`: The one-page summary report covering the architecture decisions and Bonus question (Reasoning-Aware Adapter).
- `requirements.txt`: Required python packages to run the scripts.

## Setup Instructions

Ensure you have Python 3.8+ installed.

1. Unzip the project folder and navigate to it:
   ```bash
   cd vexoo_assignment
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage Instructions

### Part 1: Document Ingestion (Knowledge Pyramid)
To run the ingestion pipeline and test the retrieval query matching, simply execute the `ingestion.py` script:
```bash
python ingestion.py
```
This will initialize a mock document, slice it using a sliding window strategy, convert the chunks into 4-layer Knowledge Pyramids, and resolve a set of sample queries using TF-IDF and Cosine Similarity.

### Part 2: Train a Reasoning Model (LLaMA LoRA)
To view the training pipeline setup for GSM8K LoRA adaptation on LLaMA:
```bash
python train.py
```
*Note:* The `train.py` script assumes authentication with Hugging Face to access `meta-llama/Llama-3.2-1B`. You would need to run `huggingface-cli login` in your terminal prior to full execution. Currently, the actual `.train()` and `.evaluate()` methods are printed/mocked to prevent immediate hardware overload or token errors upon execution verification.
