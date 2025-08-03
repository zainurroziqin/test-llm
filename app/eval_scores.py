"""
Evaluasi Model Fine-tuned vs Original
File: app/eval_scores.py
"""

import os
import json
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from difflib import SequenceMatcher
import re
import logging
from datetime import datetime

# Set MPS fallback for compatibility
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    def __init__(self,
                 data_path="data/qa_lora.jsonl",
                 model_path="models/tinyllama-qa-lora",
                 results_dir="results"):
        self.data_path = data_path
        self.model_path = model_path
        self.results_dir = results_dir
        self.model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        # Create results directory
        os.makedirs(results_dir, exist_ok=True)

        self.tokenizer = None
        self.original_model = None
        self.finetuned_model = None
        self.device = self._get_device()

    def _get_device(self):
        """Get the best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def load_models(self):
        """Load original dan fine-tuned models"""
        logger.info("Loading models untuk evaluasi...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            # Load original model
            logger.info(f"Loading original model on {self.device}...")
            self.original_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )

            if self.device != "cuda":
                self.original_model = self.original_model.to(self.device)

            # Load fine-tuned model
            logger.info("Loading fine-tuned model...")
            if os.path.exists(self.model_path):
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None
                )

                if self.device != "cuda":
                    base_model = base_model.to(self.device)

                self.finetuned_model = PeftModel.from_pretrained(base_model, self.model_path)
            else:
                logger.warning(f"Fine-tuned model tidak ditemukan di: {self.model_path}")
                self.finetuned_model = None

        except RuntimeError as e:
            if "MPS" in str(e):
                logger.warning("MPS device error, falling back to CPU...")
                self.device = "cpu"
                self.load_models()  # Retry with CPU
            else:
                raise e

        logger.info(f"Models berhasil dimuat on {self.device}!")

    def load_test_data(self):
        """Load test data dari JSONL"""
        logger.info(f"Loading test data dari: {self.data_path}")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file tidak ditemukan: {self.data_path}")

        data = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))

        logger.info(f"Test data berhasil dimuat: {len(data)} samples")
        return data

    def generate_answer(self, model, prompt, max_length=150):
        """Generate jawaban dari model dengan proper device handling"""
        try:
            # Tokenize with attention mask
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
                return_attention_mask=True
            )

            # Move inputs to model device
            model_device = next(model.parameters()).device
            input_ids = inputs['input_ids'].to(model_device)
            attention_mask = inputs['attention_mask'].to(model_device)

            with torch.no_grad():
                start_time = time.time()
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
                inference_time = time.time() - start_time

            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract hanya bagian assistant
            if "### Assistant:" in response:
                answer = response.split("### Assistant:")[-1].strip()
            else:
                answer = response[len(prompt):].strip()

            return answer, inference_time

        except RuntimeError as e:
            if "MPS" in str(e) or "Placeholder storage" in str(e):
                logger.warning("MPS/Device error during generation, trying CPU fallback...")

                # Move model to CPU temporarily
                original_device = next(model.parameters()).device
                model = model.to('cpu')

                # Retry generation on CPU
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                    return_attention_mask=True
                )

                with torch.no_grad():
                    start_time = time.time()
                    outputs = model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        max_length=max_length,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        repetition_penalty=1.1
                    )
                    inference_time = time.time() - start_time

                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

                # Extract answer
                if "### Assistant:" in response:
                    answer = response.split("### Assistant:")[-1].strip()
                else:
                    answer = response[len(prompt):].strip()

                # Move model back to original device
                model = model.to(original_device)

                return answer, inference_time
            else:
                raise e

    def calculate_similarity(self, text1, text2):
        """Calculate similarity antara dua text"""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def extract_keywords(self, text):
        """Extract keywords dari text"""
        words = re.findall(r'\b\w+\b', text.lower())
        stop_words = {'adalah', 'di', 'pada', 'yang', 'dengan', 'untuk', 'dan', 'atau', 'dari', 'ke', 'dalam', 'oleh',
                      'sebagai', 'seorang', 'tahun', 'sekitar', 'memiliki', 'berada'}
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        return set(keywords)

    def evaluate_single_qa(self, prompt, expected_answer):
        """Evaluasi single QA pair"""
        results = {
            'prompt': prompt,
            'expected': expected_answer,
            'question': prompt.split("### User:")[1].split("### Assistant:")[0].strip()
        }

        # Generate dari original model
        orig_answer, orig_time = self.generate_answer(self.original_model, prompt)
        results['original_answer'] = orig_answer
        results['original_time'] = orig_time

        # Generate dari fine-tuned model (jika ada)
        if self.finetuned_model:
            ft_answer, ft_time = self.generate_answer(self.finetuned_model, prompt)
            results['finetuned_answer'] = ft_answer
            results['finetuned_time'] = ft_time

            # Calculate similarities
            orig_similarity = self.calculate_similarity(orig_answer, expected_answer)
            ft_similarity = self.calculate_similarity(ft_answer, expected_answer)

            results['original_similarity'] = orig_similarity
            results['finetuned_similarity'] = ft_similarity
            results['improvement'] = ft_similarity - orig_similarity

            # Keyword analysis
            expected_keywords = self.extract_keywords(expected_answer)
            orig_keywords = self.extract_keywords(orig_answer)
            ft_keywords = self.extract_keywords(ft_answer)

            orig_keyword_overlap = len(expected_keywords & orig_keywords) / max(len(expected_keywords), 1)
            ft_keyword_overlap = len(expected_keywords & ft_keywords) / max(len(expected_keywords), 1)

            results['original_keyword_overlap'] = orig_keyword_overlap
            results['finetuned_keyword_overlap'] = ft_keyword_overlap

        return results

    def run_evaluation(self):
        """Jalankan evaluasi lengkap"""
        logger.info("🧪 Memulai evaluasi model...")

        # Load data dan models
        test_data = self.load_test_data()
        self.load_models()

        all_results = []
        total_improvement = 0
        better_count = 0

        print("\n" + "=" * 100)
        print("HASIL EVALUASI DETAIL")
        print("=" * 100)
        print(f"Device: {self.device}")

        for i, item in enumerate(test_data):
            prompt = item['prompt']
            expected = item['labels']

            print(f"\n📝 Test {i + 1}/{len(test_data)}")
            print(f"Q: {prompt.split('### User:')[1].split('### Assistant:')[0].strip()}")
            print(f"Expected: {expected}")
            print("-" * 80)

            result = self.evaluate_single_qa(prompt, expected)
            all_results.append(result)

            print(f"🔵 Original: {result['original_answer']}")
            if 'original_similarity' in result:
                print(f"   Similarity: {result['original_similarity']:.3f}")
            print(f"   Time: {result['original_time']:.2f}s")

            if self.finetuned_model:
                print(f"🟢 Fine-tuned: {result['finetuned_answer']}")
                print(f"   Similarity: {result['finetuned_similarity']:.3f}")
                print(f"   Time: {result['finetuned_time']:.2f}s")
                print(f"   Improvement: {result['improvement']:+.3f}")

                if result['improvement'] > 0:
                    better_count += 1
                    print("   ✅ BETTER")
                else:
                    print("   ❌ WORSE")

                total_improvement += result['improvement']

        # Summary statistics
        if self.finetuned_model and all_results:
            avg_improvement = total_improvement / len(all_results)
            improvement_rate = better_count / len(all_results) * 100

            avg_orig_similarity = sum(r['original_similarity'] for r in all_results) / len(all_results)
            avg_ft_similarity = sum(r['finetuned_similarity'] for r in all_results) / len(all_results)

            avg_orig_time = sum(r['original_time'] for r in all_results) / len(all_results)
            avg_ft_time = sum(r['finetuned_time'] for r in all_results) / len(all_results)

            print("\n" + "=" * 100)
            print("📊 SUMMARY STATISTICS")
            print("=" * 100)
            print(f"Device used: {self.device}")
            print(f"Total test cases: {len(all_results)}")
            print(f"Cases improved: {better_count}/{len(all_results)} ({improvement_rate:.1f}%)")
            print(f"Average improvement: {avg_improvement:+.3f}")
            print(f"Average similarity - Original: {avg_orig_similarity:.3f}")
            print(f"Average similarity - Fine-tuned: {avg_ft_similarity:.3f}")
            print(f"Average inference time - Original: {avg_orig_time:.3f}s")
            print(f"Average inference time - Fine-tuned: {avg_ft_time:.3f}s")
            print(f"Speed ratio: {avg_orig_time / avg_ft_time:.2f}x")

        # Save results
        self.save_results(all_results)

        logger.info("✅ Evaluasi selesai!")
        return all_results

    def save_results(self, results):
        """Save hasil evaluasi ke file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save detailed results
        results_file = os.path.join(self.results_dir, f"evaluation_results_{timestamp}.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        # Save summary
        if self.finetuned_model and results:
            summary = {
                'timestamp': timestamp,
                'device': self.device,
                'total_cases': len(results),
                'cases_improved': sum(1 for r in results if r.get('improvement', 0) > 0),
                'average_improvement': sum(r.get('improvement', 0) for r in results) / len(results),
                'average_original_similarity': sum(r.get('original_similarity', 0) for r in results) / len(results),
                'average_finetuned_similarity': sum(r.get('finetuned_similarity', 0) for r in results) / len(results),
                'average_original_time': sum(r['original_time'] for r in results) / len(results),
                'average_finetuned_time': sum(r.get('finetuned_time', 0) for r in results) / len(results)
            }

            summary_file = os.path.join(self.results_dir, f"evaluation_summary_{timestamp}.json")
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Hasil evaluasi disimpan di: {results_file}")


def main():
    """Main function"""
    print("TinyLlama Model Evaluation")
    print("=" * 50)

    evaluator = ModelEvaluator(
        data_path="data/qa_lora.jsonl",
        model_path="models/tinyllama-qa-lora",
        results_dir="results"
    )

    evaluator.run_evaluation()


if __name__ == "__main__":
    main()