import os
import sys
import json

# Load the optional training dependencies; the script can also run a clearly marked demo path.
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer
    HAS_HF_STACK = True
except ImportError:
    HAS_HF_STACK = False

def run_lora_finetuning(
    dataset_path: str,
    output_dir: str,
    base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 3,
    batch_size: int = 4
):
    """
    Run LoRA fine-tuning when the Hugging Face training stack is available.
    Otherwise, print a clearly labelled demo run without creating model weights.
    """
    print("=" * 60)
    print("[*] Zenith LLMOps: Parameter-Efficient Fine-Tuning (PEFT / LoRA)")
    print(f"Base Model ID : {base_model_id}")
    print(f"Dataset Path  : {dataset_path}")
    print(f"Output Directory: {output_dir}")
    print("=" * 60)

    # 1. Load SFT training dataset
    if not os.path.exists(dataset_path):
        print(f"[!] Error: Dataset file not found at {dataset_path}. Run data_ingestion.py first.")
        sys.exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]
    print(f"[*] Loaded {len(samples)} fine-tuning samples.")

    # 2. Check for PyTorch & HF Stack availability
    if not HAS_HF_STACK:
        print("\n[!] Hugging Face SFT/PEFT dependencies or GPU drivers not fully loaded on this host.")
        print("[*] Transitioning to training simulation mode...")
        print("[*] [Instructional Note] On a CUDA-equipped cluster, this script executes native LoRA fine-tuning.")
        
        # Show progress only. These are not training metrics.
        for epoch in range(1, epochs + 1):
            print(f"\n[Simulation] Epoch {epoch}/{epochs}")
            for step in range(1, 5):
                print(f"  Demo step {step}/4")

        os.makedirs(output_dir, exist_ok=True)
        notice_path = os.path.join(output_dir, "SIMULATION_ONLY.txt")
        with open(notice_path, "w", encoding="utf-8") as f:
            f.write(
                "This directory was created by the demo fallback. "
                "No model training occurred and no adapter weights were produced.\\n"
            )

        print(f"[Simulation] No trained adapter was produced. See {notice_path}.")
        print("=" * 60)
        return

    # 3. Native Hugging Face / PyTorch Training Loop
    print("\n[*] Initializing Hugging Face PEFT LoRA Config...")
    
    # Define LoRA Configuration
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    print(f"[*] Loading base model tokenizer: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"[*] Loading base model causal LLM: {base_model_id}")
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map=device_map
    )

    print("[*] Applying PEFT/LoRA adapter mapping...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Configure training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=2,
        evaluation_strategy="no",
        save_strategy="epoch",
        learning_rate=5e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        warmup_ratio=0.03,
        report_to="none"
    )

    # Initialize SFTTrainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=samples,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args
    )

    print("[*] Starting training process...")
    trainer.train()

    print(f"[*] Saving fine-tuned PEFT adapter to {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("[*] Training completed successfully.")
    print("=" * 60)

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_file = os.path.join(script_dir, "dataset", "train_sft.jsonl")
    weights_dir = os.path.join(script_dir, "fine_tuned_weights")
    run_lora_finetuning(dataset_file, weights_dir)
