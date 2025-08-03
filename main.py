from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # atau LLaMA-2 jika punya akses
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

prompt = (
    "Q: Siapa presiden pertama Indonesia?\n"
    "A: Soekarno.\n"
    "Q: Siapa presiden Indonesia tahun 2025?\n"
    "A:"
)
response = generator(prompt, max_new_tokens=200)[0]["generated_text"]
print(response)
