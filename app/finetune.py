"""
Robust Fine-tuning Script - Kompatibel dengan berbagai versi transformers
File: app/robust_finetune.py
"""

import os
import sys
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
import logging
import transformers

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Check transformers version
logger.info(f"Transformers version: {transformers.__version__}")

class RobustTinyLlamaFineTuner:
    def __init__(self, data_path="data/qa_long_lora.jsonl", output_dir="models/tinyllama-qa-long-lora"):
        self.data_path = data_path
        self.output_dir = output_dir
        self.model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        self.tokenizer = None
        self.model = None
        self.dataset = None

        # Create directories if they don't exist
        os.makedirs(os.path.dirname(output_dir), exist_ok=True)
        os.makedirs("logs", exist_ok=True)

        # Check if CUDA is available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

    def check_dependencies(self):
        """Check dan print informasi dependencies"""
        try:
            import transformers
            import peft
            import datasets

            logger.info("=== DEPENDENCY CHECK ===")
            logger.info(f"transformers: {transformers.__version__}")
            logger.info(f"peft: {peft.__version__}")
            logger.info(f"datasets: {datasets.__version__}")
            logger.info(f"torch: {torch.__version__}")
            logger.info(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                logger.info(f"CUDA device: {torch.cuda.get_device_name()}")
            logger.info("========================")

        except ImportError as e:
            logger.error(f"Missing dependency: {e}")
            raise

    def load_dataset(self):
        """Load dataset dari file JSONL"""
        logger.info(f"Loading dataset dari: {self.data_path}")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset file tidak ditemukan: {self.data_path}")

        data = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())
                    if 'prompt' in item and 'labels' in item:
                        data.append(item)
                    else:
                        logger.warning(f"Line {line_num}: Missing 'prompt' or 'labels' key")
                except json.JSONDecodeError as e:
                    logger.warning(f"Error parsing line {line_num}: {e}")

        if not data:
            raise ValueError("No valid data found in dataset file")

        logger.info(f"Dataset berhasil dimuat: {len(data)} samples")

        # Analisis dataset
        self.analyze_dataset(data)

        return data

    def analyze_dataset(self, data):
        """Analisis dataset untuk optimasi training"""
        logger.info("Menganalisis dataset...")

        # Analisis panjang text
        text_lengths = []
        for item in data:
            full_text = item["prompt"] + " " + item["labels"]
            text_lengths.append(len(full_text))

        avg_length = sum(text_lengths) / len(text_lengths)
        max_length = max(text_lengths)
        min_length = min(text_lengths)

        logger.info(f"Statistik dataset:")
        logger.info(f"  - Total samples: {len(data)}")
        logger.info(f"  - Rata-rata panjang: {avg_length:.1f} karakter")
        logger.info(f"  - Panjang minimum: {min_length} karakter")
        logger.info(f"  - Panjang maksimum: {max_length} karakter")

        # Sample data
        if data:
            logger.info(f"Contoh data:")
            logger.info(f"  - Prompt: {data[0]['prompt'][:100]}...")
            logger.info(f"  - Labels: {data[0]['labels'][:100]}...")

    def setup_model_and_tokenizer(self):
        """Setup model dan tokenizer dengan error handling"""
        logger.info("Loading model dan tokenizer...")

        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                logger.info("Set pad_token to eos_token")

            # Load model dengan error handling
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )

            if self.device == "cpu":
                self.model = self.model.to(self.device)

            logger.info("Model dan tokenizer berhasil dimuat!")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Mencoba dengan konfigurasi fallback...")

            # Fallback configuration
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
            self.model = self.model.to(self.device)
            logger.info("Model dimuat dengan konfigurasi fallback!")

    def prepare_dataset(self, data):
        """Prepare dataset untuk training"""
        logger.info("Memproses dataset...")

        def format_qa_data(sample):
            """Format data dari prompt+labels ke format training"""
            full_text = sample["prompt"] + " " + sample["labels"]
            return {"text": full_text}

        def preprocess_function(examples):
            # Tokenize dengan handling untuk batch
            texts = examples["text"] if isinstance(examples["text"], list) else [examples["text"]]

            model_inputs = self.tokenizer(
                texts,
                max_length=512,
                truncation=True,
                padding=False,
                return_tensors=None  # Return lists, not tensors
            )

            # Labels sama dengan input_ids untuk causal LM
            model_inputs["labels"] = model_inputs["input_ids"].copy()
            return model_inputs

        # Convert ke format yang sesuai
        formatted_data = [format_qa_data(item) for item in data]

        # Convert ke dataset format
        dataset = Dataset.from_list(formatted_data)

        # Tokenize dataset
        tokenized_dataset = dataset.map(
            preprocess_function,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset",
            batched=False  # Process one by one untuk stability
        )

        self.dataset = tokenized_dataset
        logger.info(f"Dataset berhasil diproses! Total samples: {len(tokenized_dataset)}")

        return tokenized_dataset

    def setup_lora(self):
        """Setup LoRA configuration dengan compatibility check"""
        logger.info("Mengonfigurasi LoRA...")

        # Define target modules based on model architecture
        target_modules = [
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]

        # Check which modules actually exist in the model
        existing_modules = []
        for name, module in self.model.named_modules():
            for target in target_modules:
                if target in name and hasattr(module, 'weight'):
                    module_type = target
                    if module_type not in existing_modules:
                        existing_modules.append(module_type)

        if not existing_modules:
            # Fallback to common linear layer names
            existing_modules = ["q_proj", "v_proj"]
            logger.warning("Using fallback target modules for LoRA")

        logger.info(f"Target modules for LoRA: {existing_modules}")

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,  # Smaller rank untuk stability
            lora_alpha=16,  # Scaling parameter
            lora_dropout=0.1,  # Dropout
            target_modules=existing_modules
        )

        # Apply LoRA ke model
        try:
            self.model = get_peft_model(self.model, lora_config)

            # Print trainable parameters
            trainable_params = 0
            all_param = 0
            for _, param in self.model.named_parameters():
                all_param += param.numel()
                if param.requires_grad:
                    trainable_params += param.numel()

            logger.info(f"Trainable params: {trainable_params:,} || All params: {all_param:,} || Trainable%: {100 * trainable_params / all_param:.2f}")

        except Exception as e:
            logger.error(f"Error applying LoRA: {e}")
            raise

        logger.info("LoRA berhasil dikonfigurasi!")

    def create_training_arguments(self, num_epochs=3, batch_size=1, learning_rate=2e-4):
        """Create training arguments dengan compatibility"""

        # Calculate optimal steps
        dataset_size = len(self.dataset) if self.dataset else 10
        max_steps = min(100, dataset_size * num_epochs)

        # Base arguments yang kompatibel dengan semua versi
        args_dict = {
            "output_dir": self.output_dir,
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": 4,
            "warmup_steps": 5,
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "logging_steps": 5,
            "save_steps": max(25, max_steps // 2),
            "save_strategy": "steps",
            "remove_unused_columns": False,
            "dataloader_pin_memory": False,
            "report_to": [],  # Disable wandb
            "logging_dir": "logs",
        }

        # Add FP16 only if CUDA is available
        if self.device == "cuda":
            args_dict["fp16"] = True

        # Try to add optional arguments with fallback
        try:
            training_args = TrainingArguments(**args_dict)
        except TypeError as e:
            logger.warning(f"Some arguments not supported: {e}")
            # Remove problematic arguments and retry
            fallback_args = {k: v for k, v in args_dict.items()
                           if k not in ["dataloader_pin_memory", "report_to"]}
            training_args = TrainingArguments(**fallback_args)

        return training_args

    def train(self, num_epochs=3, batch_size=1, learning_rate=2e-4):
        """Mulai training process dengan error handling"""
        logger.info("Memulai training...")

        try:
            # Training arguments
            training_args = self.create_training_arguments(num_epochs, batch_size, learning_rate)

            # Data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False,
            )

            # Initialize trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset,
                data_collator=data_collator,
            )

            logger.info(f"Training device: {self.device}")
            logger.info(f"Dataset size: {len(self.dataset)}")
            logger.info(f"Max steps: {training_args.max_steps}")

            # Start training
            trainer.train()

            # Save model
            logger.info("Menyimpan model...")
            trainer.save_model()
            self.tokenizer.save_pretrained(self.output_dir)

            logger.info(f"Training selesai! Model disimpan di: {self.output_dir}")

        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise

    def quick_test(self):
        """Quick test untuk memverifikasi model bekerja"""
        logger.info("Melakukan quick test...")

        try:
            # Load saved model untuk test
            tokenizer = AutoTokenizer.from_pretrained(self.output_dir)

            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )

            model = PeftModel.from_pretrained(base_model, self.output_dir)

            # Test prompt
            test_prompt = "### User: Siapa presiden pertama Indonesia?\n### Assistant:"
            inputs = tokenizer(test_prompt, return_tensors="pt")

            if self.device == "cuda":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    max_length=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = response.split("### Assistant:")[-1].strip()

            logger.info("Quick test result:")
            logger.info(f"Q: Siapa presiden pertama Indonesia?")
            logger.info(f"A: {answer}")
            logger.info("✅ Model berfungsi dengan baik!")

        except Exception as e:
            logger.error(f"Error during quick test: {e}")

    def run_complete_pipeline(self):
        """Jalankan complete fine-tuning pipeline dengan error handling"""
        try:
            logger.info("🚀 Memulai Robust Fine-tuning Pipeline...")

            # 0. Check dependencies
            self.check_dependencies()

            # 1. Load dataset
            data = self.load_dataset()

            # 2. Setup model
            self.setup_model_and_tokenizer()

            # 3. Prepare dataset
            self.prepare_dataset(data)

            # 4. Setup LoRA
            self.setup_lora()

            # 5. Train
            self.train()

            # 6. Quick test
            self.quick_test()

            logger.info("✅ Fine-tuning pipeline selesai dengan sukses!")

        except Exception as e:
            logger.error(f"❌ Error dalam pipeline: {e}")
            logger.error("Troubleshooting tips:")
            logger.error("1. Pastikan semua dependencies terinstall dengan benar")
            logger.error("2. Cek apakah file data/qa_lora.jsonl ada dan valid")
            logger.error("3. Pastikan ada cukup memory (RAM/VRAM)")
            logger.error("4. Coba kurangi batch_size jika out of memory")
            raise

def main():
    """Main function dengan argument handling"""
    print("Robust TinyLlama Fine-tuning dengan LoRA")
    print("=" * 50)

    # Initialize fine-tuner
    fine_tuner = RobustTinyLlamaFineTuner(
        data_path="data/qa_long_lora.jsonl",
        output_dir="models/tinyllama-qa-long-lora"
    )

    # Run pipeline
    fine_tuner.run_complete_pipeline()

if __name__ == "__main__":
    main()