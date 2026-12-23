# TinyLlama-1.1B 4-bit QLoRA Fine-Tuning Pipeline

- **Source PDF**: `C:\Project\GenAI-Projects\Metformin-Lipid-Therapy-Knowledge.pdf`
- **Base Model**: `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T`
- **Quantization**: 4-bit NormalFloat4 (NF4) with double quantization
- **LoRA Hyperparameters**: `r=16`, `alpha=32`, `dropout=0.05`
- **Sequence Packing**: `block_size=512`, Train/Val split `85% / 15%`

**Step-by-Step Pipeline Overview**
1. Setup & Configuration (Steps 1 – 3)
Library Installation: Installs crucial packages including pymupdf (for PDF text extraction), datasets (for efficient data handling), and Hugging Face tools (transformers, accelerate, peft, and bitsandbytes) for optimized 4-bit QLoRA training.
Global Configurations: Uses a dataclass structure to manage model paths, learning rate ( 2×10−4 ), sequence block sizes, and PEFT hyper-parameters (lora_r=16, lora_alpha=32).
2. PDF Text Extraction & Cleaning (Steps 4 – 8)
Text Extraction: Uses PyMuPDF to extract raw page-level text from Metformin-Lipid-Therapy-Knowledge.pdf.
Robust Cleansing: Removes hidden Unicode symbols, invisible zero-width spaces (\u200b, \ufeff), page-number noise, and joins hyphenated line breaks (e.g., converting gluconeogene-\nsis back to gluconeogenesis).
Paragraph Processing: Splits clean documents into standalone paragraphs, filters out elements shorter than 80 characters, and removes duplicate content units.
3. HF Dataset Conversion & Tokenizer Prep (Steps 9 – 12)
Dataset Generation: Splits the cleaned paragraphs into Training ( 85% ) and Validation ( 15% ) splits.
Text Packing: Converts textual characters to token IDs and packs them into uniform, highly efficient sequence training blocks of length 512 to maximize GPU computation throughput.
4. Quantized Loading & Adapter Configuration (Steps 13 – 15)
4-bit Quantization (QLoRA): Loads the base model TinyLlama-1.1B in 4-bit precision using NormalFloat4 (nf4) config to save memory.
LoRA Target Injection: Injects low-rank trainable weight matrices into attention layers (q_proj, v_proj, etc.), making only  1.13%  ( 12.6M  parameters) of the model trainable.
5. Model Training (Steps 16 – 18)
Trainer Execution: Instantiates Hugging Face's Trainer using customized optimization parameters (Cosine learning rate scheduling, mixed precision FP16, and batch size scaling via gradient accumulation).
6. Serialization & Secure Cloud Export (Steps 19 – 20)
Model Archiving: Saves the resulting LoRA adapters locally, then uses a secure token (WRITE_TOKEN) to programmatically verify your profile and push the private adapter directly to your personal Hugging Face repository.
7. Verification, Inference & Merging (Steps 21 – 24)
Causal Completion: Re-loads the base model, merges the saved LoRA adapter, and evaluates performance by running domain text completions.
Final Merge: Compiles and saves a unified, deployment-ready stand-alone model folder.
