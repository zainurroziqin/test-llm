# app/model_loader.py
import torch
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FineTunedLLM:
    def __init__(self, base_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                 lora_model_path="models/tinyllama-qa-lora"):
        self.base_model_name = base_model_name
        self.lora_model_path = lora_model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Using device: {self.device}")

        # Load tokenizer dan model
        self._load_model()

    def _load_model(self):
        """Load base model dan LoRA adapter"""
        try:
            logger.info("Loading tokenizer...")
            # Load tokenizer dari fine-tuned model directory
            if os.path.exists(self.lora_model_path):
                self.tokenizer = AutoTokenizer.from_pretrained(self.lora_model_path)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.padding.side = "left"

            logger.info("Loading base model...")
            # Load base model
            self.base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )

            # Load LoRA adapter jika ada
            if os.path.exists(self.lora_model_path):
                logger.info(f"Loading LoRA adapter from {self.lora_model_path}...")
                self.model = PeftModel.from_pretrained(self.base_model, self.lora_model_path)
                logger.info("✅ Fine-tuned model dengan LoRA berhasil dimuat!")
            else:
                logger.warning(f"LoRA model path tidak ditemukan: {self.lora_model_path}")
                logger.info("Menggunakan base model tanpa fine-tuning...")
                self.model = self.base_model

            if self.device == "cpu":
                self.model = self.model.to(self.device)

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def generate(self, prompt, max_length=512, temperature=0.7, do_sample=True):
        """Generate response dari prompt"""
        try:
            # Format prompt sesuai dengan format training
            formatted_prompt = f"### User: {prompt}\n### Assistant:"

            # Tokenize input
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length // 2, # Sisakan ruang untuk output
                padding = True
            )

            # Move ke device yang tepat
            if self.device == "cuda":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=max_length,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    num_return_sequences=1
                )

            # Decode response
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract hanya bagian Assistant response
            if "### Assistant:" in full_response:
                response = full_response.split("### Assistant:")[-1].strip()
            else:
                response = full_response.strip()

            return response

        except Exception as e:
            logger.error(f"Error during generation: {e}")
            return f"Error: {str(e)}"

    def __call__(self, prompt):
        """Make object callable untuk kompatibilitas dengan API"""
        return self.generate(prompt)


# Global variable untuk model instance
_llm_instance = None


def get_llm(base_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            lora_model_path="models/tinyllama-qa-lora"):
    """Get LLM instance (singleton pattern)"""
    global _llm_instance

    if _llm_instance is None:
        logger.info("Initializing fine-tuned LLM...")
        _llm_instance = FineTunedLLM(base_model_name, lora_model_path)
        logger.info("LLM initialization complete!")

    return _llm_instance


# Backward compatibility - jika ada kode lama yang menggunakan cara lain
def load_model():
    """Legacy function untuk backward compatibility"""
    return get_llm()


# Test function
def test_model():
    """Test function untuk memverifikasi model bekerja"""
    llm = get_llm()

    test_prompts = [
        "Siapa presiden pertama Indonesia?",
        "Jelaskan tentang proklamasi kemerdekaan Indonesia",
        "Apa itu Pancasila?"
    ]

    print("Testing fine-tuned model:")
    print("=" * 50)

    for prompt in test_prompts:
        print(f"Q: {prompt}")
        response = llm(prompt)
        print(f"A: {response}")
        print("-" * 30)


if __name__ == "__main__":
    test_model()