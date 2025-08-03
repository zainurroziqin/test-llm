# diagnostics.py - Run this to identify the issue
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import numpy as np

BASE_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_ID = Path(__file__).resolve().parents[1] / "outputs" / "tinyllama-qa-lora" / "checkpoint-3"


def diagnose_model():
    print("=== Model Diagnostics ===")

    # Check PyTorch and device info
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")

    # Load tokenizer
    print("\n1. Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"Tokenizer loaded. Vocab size: {len(tok)}")

    # Test different devices and dtypes
    devices_to_test = ["cpu"]
    if torch.cuda.is_available():
        devices_to_test.append("cuda")
    if torch.backends.mps.is_available():
        devices_to_test.append("mps")

    dtypes_to_test = [torch.float32, torch.float16]

    for device in devices_to_test:
        for dtype in dtypes_to_test:
            print(f"\n2. Testing device={device}, dtype={dtype}")

            try:
                # Load base model
                base = AutoModelForCausalLM.from_pretrained(
                    BASE_ID,
                    torch_dtype=dtype,
                    device_map={"": device},
                ).eval()

                print(f"   Base model loaded successfully")

                # Test base model inference
                test_prompt = "Hello, how are you?"
                inputs = tok.encode(test_prompt, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = base(inputs)
                    logits = outputs.logits[0, -1, :]

                    # Check for issues in logits
                    has_nan = torch.isnan(logits).any().item()
                    has_inf = torch.isinf(logits).any().item()
                    min_val = logits.min().item()
                    max_val = logits.max().item()

                    print(
                        f"   Base model logits - NaN: {has_nan}, Inf: {has_inf}, Min: {min_val:.3f}, Max: {max_val:.3f}")

                    if not has_nan and not has_inf:
                        # Test softmax
                        probs = torch.softmax(logits, dim=-1)
                        prob_nan = torch.isnan(probs).any().item()
                        prob_inf = torch.isinf(probs).any().item()
                        prob_neg = (probs < 0).any().item()

                        print(f"   Softmax probs - NaN: {prob_nan}, Inf: {prob_inf}, Negative: {prob_neg}")

                        if not any([prob_nan, prob_inf, prob_neg]):
                            print("   ✓ Base model works fine")
                        else:
                            print("   ✗ Base model has probability issues")
                    else:
                        print("   ✗ Base model has logit issues")

                # Now test with PEFT
                try:
                    print(f"   Loading PEFT adapter...")
                    lora = PeftModel.from_pretrained(base, ADAPTER_ID)
                    merged_model = lora.merge_and_unload().eval()

                    # Test merged model
                    with torch.no_grad():
                        outputs = merged_model(inputs)
                        logits = outputs.logits[0, -1, :]

                        has_nan = torch.isnan(logits).any().item()
                        has_inf = torch.isinf(logits).any().item()
                        min_val = logits.min().item()
                        max_val = logits.max().item()

                        print(
                            f"   PEFT model logits - NaN: {has_nan}, Inf: {has_inf}, Min: {min_val:.3f}, Max: {max_val:.3f}")

                        if not has_nan and not has_inf:
                            probs = torch.softmax(logits, dim=-1)
                            prob_nan = torch.isnan(probs).any().item()
                            prob_inf = torch.isinf(probs).any().item()
                            prob_neg = (probs < 0).any().item()

                            print(f"   PEFT softmax probs - NaN: {prob_nan}, Inf: {prob_inf}, Negative: {prob_neg}")

                            if not any([prob_nan, prob_inf, prob_neg]):
                                print("   ✓ PEFT model works fine")
                            else:
                                print("   ✗ PEFT model has probability issues")
                        else:
                            print("   ✗ PEFT model has logit issues")

                    del lora, merged_model

                except Exception as e:
                    print(f"   PEFT loading failed: {e}")

                del base
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

            except Exception as e:
                print(f"   Failed to load model: {e}")

    print("\n=== Diagnosis Complete ===")


if __name__ == "__main__":
    diagnose_model()