import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    # Check GPU
    if not torch.cuda.is_available():
        print("CUDA is not available.")
        return

    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("Loading model on GPU...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    prompt = "Explain Retrieval Augmented Generation in simple terms."

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    print("Generating response...")
    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.2
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\nModel Output:\n")
    print(response)

if __name__ == "__main__":
    main()