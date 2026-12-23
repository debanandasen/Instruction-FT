#!/usr/bin/env python3
"""
End-to-End 4-bit QLoRA Fine-Tuning Pipeline for TinyLlama-1.1B
Source Corpus : C:\Project\GenAI-Projects\Metformin-Lipid-Therapy-Knowledge.pdf
Base Model    : TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
LoRA Config   : r=16, alpha=32, dropout=0.05
Block Size    : 512 tokens | LR: 2e-4 (Cosine)

Usage:
    1. Install dependencies:
       pip install -r requirements.txt
    2. Set your Hugging Face write token securely:
       export HF_WRITE_TOKEN="hf_..."
    3. Run the 24-step pipeline:
       python train_tinyllama_metformin_qlora.py
"""

# =============================================================================
# STAGE 1: SETUP & CONFIGURATION (Steps 1–3)
# =============================================================================

# Step 1: Install core extraction, dataset, and 4-bit QLoRA training packages
# pip install -q --upgrade \
#     pymupdf \
#     datasets \
#     transformers \
#     accelerate \
#     peft \
#     bitsandbytes \
#     huggingface_hub \
#     scipy \
#     safetensors

# Step 2: Core imports, deterministic seeding, and hardware verification
import gc
import getpass
import json
import math
import os
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF
import torch
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def verify_hardware() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for 4-bit bitsandbytes QLoRA training."
        )
    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU detected: {device_name} ({vram_gb:.2f} GB VRAM)")


verify_hardware()

# Step 3: Centralized dataclass configuration for reproducible QLoRA runs
@dataclass
class TrainingConfig:
    # Source corpus & model identifiers
    pdf_path: str = "C:\\Project\\GenAI-Projects\\Metformin-Lipid-Therapy-Knowledge.pdf"
    base_model_id: str = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

    # Local artifact directories
    output_dir: str = "C:\\Project\\GenAI-Projects\\checkpoints\\tinyllama-metformin-qlora"
    adapter_save_dir: str = "C:\\Project\\GenAI-Projects\\artifacts\\tinyllama-metformin-lora-adapter"
    merged_model_dir: str = "C:\\Project\\GenAI-Projects\\artifacts\\tinyllama-metformin-merged-standalone"

    # Hugging Face Hub export settings
    hf_repo_id: str = "your-username/tinyllama-1.1b-metformin-lipid-qlora"
    private_repo: bool = True

    # Data preprocessing & packing
    seed: int = 42
    min_paragraph_chars: int = 80
    train_split_ratio: float = 0.85
    block_size: int = 512

    # PEFT / LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )

    # Optimization & precision
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    use_fp16: bool = True
    use_bf16: bool = False
    max_grad_norm: float = 0.3
    logging_steps: int = 10

    # Inference verification
    max_new_tokens: int = 160


cfg = TrainingConfig()
seed_everything(cfg.seed)
print("Active configuration loaded:", cfg.base_model_id)

# =============================================================================
# STAGE 2: PDF EXTRACTION & CLEANING (Steps 4–8)
# =============================================================================

# Step 4: Extract raw page-level text from the domain PDF using PyMuPDF
def extract_pdf_pages(pdf_path: str) -> List[str]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF corpus not found at '{path.resolve()}'. "
            "Upload or verify the path in TrainingConfig.pdf_path."
        )

    pages: List[str] = []
    with fitz.open(path) as doc:
        for page_index, page in enumerate(doc):
            # 'text' extraction preserves natural reading order and paragraph breaks
            page_text = page.get_text("text", sort=True)
            if page_text and page_text.strip():
                pages.append(page_text)

    total_chars = sum(len(p) for p in pages)
    print(f"Extracted {len(pages)} non-empty pages ({total_chars:,} raw characters).")
    return pages


raw_pages = extract_pdf_pages(cfg.pdf_path)

# Step 5: Strip hidden Unicode symbols, zero-width spaces, and control characters
INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u2060\u180e]")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def scrub_unicode_noise(text: str) -> str:
    # Normalize ligatures (fi, fl) and full-width glyphs
    text = unicodedata.normalize("NFKC", text)
    # Remove zero-width spaces, BOMs, soft hyphens, and non-printable control bytes
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = CONTROL_CHARS_RE.sub("", text)
    # Replace non-breaking spaces and standardize line endings
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    return text


unicode_cleaned_pages = [scrub_unicode_noise(p) for p in raw_pages]
print("Step 5 complete: Unicode and invisible symbols removed.")

# Step 6: Remove page-number noise and rejoin hyphenated line breaks
PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d{1,4}\s*[-–—]?)\s*$",
    flags=re.IGNORECASE,
)
HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")


def clean_page_structure(page_text: str) -> str:
    # Remove standalone page numbers like "Page 12 of 48", "- 14 -", or bare digits
    kept_lines = [
        line for line in page_text.split("\n") if not PAGE_NUMBER_LINE_RE.match(line)
    ]
    text = "\n".join(kept_lines)

    # Rejoin hyphenated line breaks (e.g., "gluconeogene-\nsis" -> "gluconeogenesis")
    text = HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)
    return text


structurally_cleaned_pages = [clean_page_structure(p) for p in unicode_cleaned_pages]
full_clean_document = "\n\n".join(structurally_cleaned_pages)
print(f"Step 6 complete: Cleaned document length = {len(full_clean_document):,} chars.")

# Step 7: Split into standalone paragraphs and filter short fragments (< 80 chars)
def segment_and_filter_paragraphs(text: str, min_chars: int) -> List[str]:
    raw_paragraphs = re.split(r"\n{2,}", text)
    valid_paragraphs: List[str] = []

    for para in raw_paragraphs:
        # Collapse single line wraps inside a paragraph into clean spaces
        normalized = re.sub(r"\s*\n\s*", " ", para)
        normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()
        if len(normalized) >= min_chars:
            valid_paragraphs.append(normalized)

    return valid_paragraphs


filtered_paragraphs = segment_and_filter_paragraphs(
    full_clean_document, min_chars=cfg.min_paragraph_chars
)
print(
    f"Step 7 complete: Retained {len(filtered_paragraphs):,} paragraphs "
    f"(>= {cfg.min_paragraph_chars} characters)."
)

# Step 8: Deduplicate content units while preserving document sequence
def deduplicate_paragraphs(paragraphs: List[str]) -> List[str]:
    seen_fingerprints = set()
    unique_paragraphs: List[str] = []

    for para in paragraphs:
        fingerprint = re.sub(r"\s+", " ", para.lower()).strip()
        if fingerprint not in seen_fingerprints:
            seen_fingerprints.add(fingerprint)
            unique_paragraphs.append(para)

    return unique_paragraphs


clean_paragraphs = deduplicate_paragraphs(filtered_paragraphs)
dropped_dups = len(filtered_paragraphs) - len(clean_paragraphs)
avg_len = sum(len(p) for p in clean_paragraphs) / max(1, len(clean_paragraphs))

print(
    f"Step 8 complete: {len(clean_paragraphs):,} unique paragraphs kept "
    f"({dropped_dups:,} duplicates removed, avg length {avg_len:.1f} chars)."
)

# =============================================================================
# STAGE 3: HF DATASET & PACKING (Steps 9–12)
# =============================================================================

# Step 9: Build Hugging Face DatasetDict with 85% Train / 15% Validation split
raw_dataset = Dataset.from_dict({"text": clean_paragraphs})

split_result = raw_dataset.train_test_split(
    test_size=round(1.0 - cfg.train_split_ratio, 4),
    seed=cfg.seed,
    shuffle=True,
)

dataset_dict = DatasetDict(
    {
        "train": split_result["train"],
        "validation": split_result["test"],
    }
)

print(
    f"Dataset splits ready — Train: {len(dataset_dict['train']):,} paragraphs, "
    f"Validation: {len(dataset_dict['validation']):,} paragraphs."
)

# Step 10: Load TinyLlama tokenizer and configure causal LM special tokens
tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id, use_fast=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(
    f"Tokenizer loaded: vocab_size={len(tokenizer):,}, "
    f"eos_token={tokenizer.eos_token!r} (id={tokenizer.eos_token_id})"
)

# Step 11: Tokenize all paragraphs into raw token ID sequences with EOS separators
eos_suffix = tokenizer.eos_token or "</s>"


def tokenize_paragraphs(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
    texts_with_eos = [t + eos_suffix for t in batch["text"]]
    return tokenizer(
        texts_with_eos,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
    )


tokenized_datasets = dataset_dict.map(
    tokenize_paragraphs,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing cleaned PDF paragraphs",
)

train_tokens = sum(len(ids) for ids in tokenized_datasets["train"]["input_ids"])
val_tokens = sum(len(ids) for ids in tokenized_datasets["validation"]["input_ids"])
print(f"Tokenized corpus: {train_tokens:,} train tokens | {val_tokens:,} validation tokens.")

# Step 12: Pack token IDs into uniform 512-token blocks for causal LM throughput
def pack_sequences(examples: Dict[str, List[List[int]]]) -> Dict[str, List[List[int]]]:
    concatenated = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated["input_ids"])

    # Drop trailing remainder smaller than one full block_size
    if total_length >= cfg.block_size:
        total_length = (total_length // cfg.block_size) * cfg.block_size

    result = {
        k: [t[i : i + cfg.block_size] for i in range(0, total_length, cfg.block_size)]
        for k, t in concatenated.items()
    }
    # Causal LM shifts labels internally inside LlamaForCausalLM
    result["labels"] = [ids.copy() for ids in result["input_ids"]]
    return result


lm_datasets = tokenized_datasets.map(
    pack_sequences,
    batched=True,
    desc=f"Packing into {cfg.block_size}-token blocks",
)

print(
    f"Packed sequence blocks ready — "
    f"Train: {len(lm_datasets['train']):,} blocks | "
    f"Validation: {len(lm_datasets['validation']):,} blocks "
    f"(length={cfg.blockSize})."
)

# =============================================================================
# STAGE 4: QUANTIZATION & LORA (Steps 13–15)
# =============================================================================

# Step 13: Define 4-bit NormalFloat4 (NF4) QLoRA quantization configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

print(
    "BitsAndBytes NF4 config ready "
    "(4-bit double-quantized weights, compute_dtype=torch.float16)."
)

# Step 14: Load TinyLlama-1.1B in 4-bit precision and prepare for k-bit QLoRA training
base_model = AutoModelForCausalLM.from_pretrained(
    cfg.base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)

# Disable KV cache during training (required when gradient checkpointing is active)
base_model.config.use_cache = False
base_model.config.pretraining_tp = 1

# Cast layernorms to fp32 and enable input grads for stable 4-bit backward passes
base_model = prepare_model_for_kbit_training(
    base_model,
    use_gradient_checkpointing=True,
)
print("4-bit quantized base model loaded and prepared for k-bit training.")

# Step 15: Inject LoRA adapters into target projection layers (~1.13% / 12.62M trainable)
lora_config = LoraConfig(
    r=cfg.lora_r,
    lora_alpha=cfg.lora_alpha,
    lora_dropout=cfg.lora_dropout,
    target_modules=list(cfg.target_modules),
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# =============================================================================
# STAGE 5: MODEL TRAINING (Steps 16–18)
# =============================================================================

# Step 16: Configure TrainingArguments (Cosine LR, FP16, Gradient Accumulation)
training_args = TrainingArguments(
    output_dir=cfg.output_dir,
    overwrite_output_dir=True,
    num_train_epochs=cfg.num_train_epochs,
    per_device_train_batch_size=cfg.per_device_train_batch_size,
    per_device_eval_batch_size=cfg.per_device_eval_batch_size,
    gradient_accumulation_steps=cfg.gradient_accumulation_steps,
    learning_rate=cfg.learning_rate,
    lr_scheduler_type=cfg.lr_scheduler_type,
    warmup_ratio=cfg.warmup_ratio,
    weight_decay=cfg.weight_decay,
    max_grad_norm=cfg.max_grad_norm,
    fp16=cfg.use_fp16,
    bf16=cfg.use_bf16,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_steps=cfg.logging_steps,
    report_to="none",
    seed=cfg.seed,
)

# Step 17: Build causal LM data collator and instantiate Hugging Face Trainer
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_datasets["train"],
    eval_dataset=lm_datasets["validation"],
    data_collator=data_collator,
)

print("Trainer instantiated successfully.")

# Step 18: Execute QLoRA fine-tuning and evaluate validation perplexity
train_result = trainer.train()
print(f"Training completed in {train_result.metrics.get('train_runtime', 0):.1f}s.")
print(f"Final training loss: {train_result.training_loss:.4f}")

eval_metrics = trainer.evaluate()
eval_loss = eval_metrics["eval_loss"]
perplexity = math.exp(eval_loss) if eval_loss < 20 else float("inf")
print(f"Validation loss: {eval_loss:.4f} | Validation perplexity: {perplexity:.2f}")

# =============================================================================
# STAGE 6: SERIALIZATION & HUB EXPORT (Steps 19–20)
# =============================================================================

# Step 19: Save trained LoRA adapter, tokenizer, and run configuration locally
adapter_path = Path(cfg.adapter_save_dir)
adapter_path.mkdir(parents=True, exist_ok=True)

model.save_pretrained(adapter_path, safe_serialization=True)
tokenizer.save_pretrained(adapter_path)

with open(adapter_path / "training_config.json", "w", encoding="utf-8") as f:
    json.dump(asdict(cfg), f, indent=2)

print(f"LoRA adapter archived locally at: {adapter_path.resolve()}")

# Step 20: Verify Hugging Face credentials via WRITE_TOKEN and push private adapter
WRITE_TOKEN = os.environ.get("HF_WRITE_TOKEN") or getpass.getpass(
    "Enter your Hugging Face WRITE_TOKEN (input hidden): "
)

if not WRITE_TOKEN or not WRITE_TOKEN.strip():
    raise ValueError("A valid Hugging Face WRITE_TOKEN is required for Hub export.")

hf_api = HfApi(token=WRITE_TOKEN)
user_profile = hf_api.whoami()
print(f"Authenticated Hugging Face account: {user_profile.get('name')}")

hf_api.create_repo(
    repo_id=cfg.hf_repo_id,
    repo_type="model",
    private=cfg.private_repo,
    exist_ok=True,
)

hf_api.upload_folder(
    folder_path=str(adapter_path),
    repo_id=cfg.hf_repo_id,
    repo_type="model",
    commit_message="Upload TinyLlama-1.1B 4-bit QLoRA adapter (Metformin-Lipid corpus)",
)

print(
    f"Adapter uploaded securely to https://huggingface.co/{cfg.hf_repo_id} "
    f"(private={cfg.private_repo})."
)

# =============================================================================
# STAGE 7: VERIFICATION & MERGING (Steps 21–24)
# =============================================================================

# Step 21: Release training GPU memory and reload base model in full precision for merging
del trainer, model, base_model
gc.collect()
torch.cuda.empty_cache()

reload_base = AutoModelForCausalLM.from_pretrained(
    cfg.base_model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True,
)

peft_model = PeftModel.from_pretrained(
    reload_base,
    str(adapter_path),
    torch_dtype=torch.float16,
)
print("Base model reloaded and saved LoRA adapter attached cleanly.")

# Step 22: Fold LoRA adapter weights directly into base transformer matrices
merged_model = peft_model.merge_and_unload()
merged_model.config.use_cache = True
merged_model.eval()

print("LoRA weights merged cleanly into unified LlamaForCausalLM weights.")

# Step 23: Verify merged model performance via domain causal text completions
eval_prompts = [
    "Metformin activates hepatic AMPK signaling, which suppresses gluconeogenesis and modulates lipid metabolism by",
    "In patients receiving statin and metformin combination therapy for mixed dyslipidemia,",
    "When renal eGFR declines below 45 mL/min/1.73m2 during chronic metformin therapy,",
]


@torch.inference_mode()
def run_causal_completion(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(merged_model.device)
    output_ids = merged_model.generate(
        **inputs,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


for idx, prompt in enumerate(eval_prompts, start=1):
    print(f"\n--- Domain Completion {idx} ---")
    print(run_causal_completion(prompt))

# Step 24: Save deployment-ready standalone merged model and run reload verification
merged_path = Path(cfg.merged_model_dir)
merged_path.mkdir(parents=True, exist_ok=True)

merged_model.save_pretrained(
    merged_path,
    safe_serialization=True,
    max_shard_size="2GB",
)
tokenizer.save_pretrained(merged_path)

# Smoke-test standalone reload (no PEFT dependency required for serving)
standalone_tokenizer = AutoTokenizer.from_pretrained(merged_path)
standalone_model = AutoModelForCausalLM.from_pretrained(
    merged_path,
    torch_dtype=torch.float16,
    device_map="auto",
)
standalone_model.eval()

test_inputs = standalone_tokenizer(
    "Metformin reduces hepatic glucose output via",
    return_tensors="pt",
).to(standalone_model.device)

with torch.inference_mode():
    smoke_out = standalone_model.generate(
        **test_inputs,
        max_new_tokens=48,
        do_sample=False,
        pad_token_id=standalone_tokenizer.eos_token_id,
    )

print("Standalone deployment model verified at:", merged_path.resolve())
print("Smoke test output:", standalone_tokenizer.decode(smoke_out[0], skip_special_tokens=True))
