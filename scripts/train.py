# argparse → used to read command-line arguments passed from SageMaker
import argparse

# os → used for file path operations
import os

# load_dataset → loads the dataset from CSV or HuggingFace hub
from datasets import load_dataset

# Transformers imports:
# AutoTokenizer → loads the correct tokenizer
# AutoModelForCausalLM → loads the correct LLM model for text generation
# TrainingArguments, Trainer → used to configure and run training
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer

# PEFT imports (Parameter Efficient Fine Tuning)
# QLoRA uses LoRA on quantized models → lightweight fine-tuning
from peft import LoraConfig, get_peft_model, TaskType


# ------------- ARGUMENT PARSER FUNCTION -------------
def parse_args():
    # Create an argument parser to read values passed from the Estimator job
    parser = argparse.ArgumentParser()

    # Base model ID (e.g., TinyLlama/TinyLlama-1.1B...)
    parser.add_argument("--model_id", type=str)

    # Number of training epochs
    parser.add_argument("--epochs", type=int)

    # Per-device batch size (per GPU)
    parser.add_argument("--per_device_train_batch_size", type=int)

    # Learning rate
    parser.add_argument("--lr", type=float)

    # Training data directory path
    # Default is the SageMaker container path for the "train" channel
    parser.add_argument(
        "--train_data",
        type=str,
        default="/opt/ml/input/data/train/"
    )

    return parser.parse_args()


# ------------- FORMAT THE RAW CSV ROW INTO A PROMPT -------------
def format_example(example):
    # Convert each row of the CSV to an instruction-input-response format
    prompt = f"""### Instruction:
{example['instruction']}
### Input:
{example['input']}
### Response:
{example['output']}"""

    # Output must return a dict because `.map()` expects that
    return {"text": prompt}


# ------------- TOKENIZATION FUNCTION -------------
def tokenize_fn(example, tokenizer):
    # Tokenize the constructed text prompt
    tokens = tokenizer(
        example["text"],
        truncation=True,        # trim if > 512 tokens
        padding="max_length",   # pad to 512
        max_length=512
    )

    # For causal LM training, labels = input IDs (shifted inside model)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


# ------------- MAIN TRAINING LOGIC -------------
def main():

    # Read all arguments passed from SageMaker
    args = parse_args()

    print("\n===== Loading Dataset =====")

    # Construct dataset file path based on provided directory
    dataset_path = os.path.join(args.train_data, "pharma_instruction_data.csv")

    # Load the CSV dataset using HF Datasets
    dataset = load_dataset("csv", data_files={"train": dataset_path})["train"]

    # Convert each row into a single prompt string
    dataset = dataset.map(format_example)

    print("\n===== Loading Tokenizer =====")

    # Load tokenizer for selected model
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    # Ensure tokenizer has a padding token → use EOS if missing
    tokenizer.pad_token = tokenizer.eos_token

    # Tokenize entire dataset efficiently
    tokenized_ds = dataset.map(
        lambda x: tokenize_fn(x, tokenizer),
        batched=True
    )

    print("\n===== Loading Base Model in 4bit =====")

    # Load the base model in 4-bit quantization (QLoRA requirement)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",     # automatically place layers on GPU/CPU
        load_in_4bit=True      # enables 4-bit quantization
    )

    print("\n===== Applying QLoRA =====")

    # LoRA configuration settings
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, # We are training a text-generation model
        r=8,                           # Rank of LoRA matrices
        lora_alpha=16,                 # Scaling factor
        lora_dropout=0.05,             # Dropout for stability
        target_modules=["q_proj", "v_proj"],  # LoRA target layers
        bias="none"
    )

    # Wrap the base model with PEFT/QLoRA adapter layers
    model = get_peft_model(model, lora_config)

    print("\n===== Setting Training Params =====")

    # Define training configuration
    training_args = TrainingArguments(
        output_dir="/opt/ml/model",   # Saved model goes here (SageMaker auto-uploads to S3)
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=8,  # Effective batch size = local_batch × 8
        learning_rate=args.lr,
        fp16=True,                     # Use mixed precision training
        logging_steps=20,              # Log every 20 steps
        save_total_limit=2,            # Only keep 2 checkpoints
        report_to="none"               # Disable WandB/MLflow logging
    )

    print("\n===== Starting Training =====")

    # Create the Trainer object and connect model, args, dataset
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds
    )

    # Run training
    trainer.train()

    print("\n===== Saving Model =====")

    # Save the fine-tuned model
    model.save_pretrained("/opt/ml/model")
    tokenizer.save_pretrained("/opt/ml/model")

    print("\n===== Training Completed Successfully =====")


# Run main() when script is executed
if __name__ == "__main__":
    main()
