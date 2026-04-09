# Vexoo Labs AI Engineer Assignment - Summary Report

## 1. Ingestion & Knowledge Pyramid Approach
I implemented a modular pipeline combining a **Sliding Window Strategy** with a **Knowledge Pyramid**.
* **Sliding Window:** I chose a character-based window (e.g., 2000 chars) with a localized overlap (e.g., 200 chars). This ensures computational simplicity while effectively preserving necessary contextual continuity across chunks without losing sentence flow.
* **Knowledge Pyramid Model:** 
  1. *Raw Text*: Unmodified original snippet.
  2. *Chunk Summary*: Simulated context extraction retrieving the first 'N' sentences as a lightweight proxy for core topic capturing.
  3. *Category Label*: Rule-based semantic routing using predefined keywords mapping strings to general topics (e.g., "Math", "Legal", "General").
  4. *Distilled Knowledge*: Extraction of topmost high-frequency tokens (minus stop words), functioning similarly to light descriptive TF-IDF vectors.
* **Retrieval Method:** Queries are transformed into vectors via Scikit-Learn `TfidfVectorizer`. They are then evaluated against an aggregated corpus (combining textual layers of the Pyramids). A straightforward Cosine Similarity match routes the prompt to the most correlated chunk.

## 2. GSM8K Training Setup
The model training is orchestrated leveraging `transformers` and `peft` algorithms for scalability:
* **Base Model**: `meta-llama/Llama-3.2-1B` initialized via AutoModelForCausalLM.
* **Dataset Management**: HuggingFace's `datasets` loads `openai/gsm8k`, slicing exactly 3,000 sets for `train` and 1,000 for `eval`. Pre-processing maps Question-Answer columns into unified conversational strings (e.g., `Question: {} \nAnswer: {}`).
* **SFT using LoRA**: Low-Rank Adaptation targets `q_proj` and `v_proj` attention modules with `r=16` and `lora_alpha=32`, vastly minimizing GPU trainable parameters while retaining complex generative reasoning memory.
* **Trainer Workflow**: Executed through HuggingFace's native `Trainer` class utilizing `paged_adamw_32bit` and half precision (`fp16`). The evaluation phase employs mocked "Exact Match" logic checking full string correlation against labeled answers.

## 3. Key Design Decisions & Assumptions
* **Modularity over Complexity**: Built isolated, testable modules (`process_document` vs `retrieve_answer`) instead of massive intertwined blocks.
* **Mock Logic Substitution**: Substituted LLM-based expensive summarizations for rule-based heuristics in the ingestion phase to purely focus on demonstrating the system design workflow without token bloat.
* **Offline Scalability**: Constructed the pipeline explicitly preventing hard dependencies on external REST API keys. It’s an adaptable baseline that expects generic LLM endpoints to slide naturally in later.

## 4. Bonus: Reasoning-Aware Adapter Architecture
Great architectures dynamically select the best execution logic. To create a **Reasoning-Aware Component**:
1. **Query Intent Router**: Given an incoming prompt, a highly quantized fast classifier (e.g., DistilBERT or even heavily optimized rule-engines) categorizes the payload into defined modalities (e.g., `[Math, Legal, General]`).
2. **Sub-Module Selection**: 
   - *Math Trigger*: Routes query explicitly into a Symbolic Solver block or initiates chains of reasoning forcing explicit step-by-step logic markers and mathematical code execution environments.
   - *Legal Trigger*: Detours prompt toward a dense RAG pipeline demanding formal citations.
   - *General Trigger*: Uses standard semantic retrieval and generic text generation.
3. This creates a scalable 'Plug-and-Play' ecosystem where specialized experts (adapters) manage intent instead of using one monolithic, confused neural network struggling to encompass all behavior bounds.
