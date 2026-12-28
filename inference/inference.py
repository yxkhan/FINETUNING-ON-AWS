from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# This function loads the model and tokenizer from the directory SageMaker provides.
# SageMaker automatically extracts model.tar.gz into /opt/ml/model
def model_fn(model_dir):
    # Load tokenizer from model directory
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # Load model in FP32 (safe for inference on GPU/CPU)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32
    )
    
    # Return model and tokenizer as a tuple so predict_fn can use them
    return model, tokenizer


# Runs every time a prediction request comes to the endpoint
def predict_fn(data, model_and_tokenizer):
    # Unpack model & tokenizer (received from model_fn)
    model, tokenizer = model_and_tokenizer
    
    # Extract the text from the incoming JSON payload
    # Example: {"inputs": "Hello!"}
    inputs = data.get("inputs")
    
    # Tokenize the input string into model-ready tensors
    tokens = tokenizer(inputs, return_tensors="pt")
    
    # Generate text from the model
    output = model.generate(
        **tokens,
        max_new_tokens=100  # Number of tokens to generate in response
    )
    
    # Decode token IDs back to clean string output
    return tokenizer.decode(output[0], skip_special_tokens=True)
