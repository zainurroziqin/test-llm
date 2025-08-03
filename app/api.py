# app/api.py
import time
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.model_loader import get_llm
import uvicorn

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="Fine-tuned TinyLlama API",
    description="API untuk model TinyLlama yang sudah di-fine-tune dengan LoRA",
    version="1.0.0"
)

# Global variables
llm = None
req_count = 0


@app.on_event("startup")
async def startup_event():
    """Initialize model saat startup"""
    global llm
    try:
        logger.info("Loading fine-tuned model...")
        llm = get_llm(
            base_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            lora_model_path="models/tinyllama-qa-lora"
        )
        logger.info("✅ Model loaded successfully!")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise


class Prompt(BaseModel):
    prompt: str
    max_length: int = 512
    temperature: float = 0.7
    do_sample: bool = True


class GenerateResponse(BaseModel):
    response: str
    latency: float
    count: int
    model_info: str


@app.get("/")
def read_root():
    """Root endpoint dengan informasi API"""
    return {
        "message": "Fine-tuned TinyLlama API",
        "status": "running",
        "model": "TinyLlama-1.1B-Chat-v1.0 + LoRA",
        "endpoints": {
            "/generate": "POST - Generate text dari prompt",
            "/health": "GET - Health check",
            "/stats": "GET - API statistics"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    global llm
    try:
        if llm is None:
            return {"status": "error", "message": "Model not loaded"}

        # Quick test
        test_response = llm.generate("Test", max_length=50)
        return {
            "status": "healthy",
            "model_loaded": True,
            "test_generation": "success",
            "requests_served": req_count
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/stats")
def get_stats():
    """Get API statistics"""
    global req_count
    return {
        "total_requests": req_count,
        "model_info": {
            "base_model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "fine_tuning": "LoRA",
            "model_path": "models/tinyllama-qa-lora"
        }
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(item: Prompt):
    """Generate text menggunakan fine-tuned model"""
    global req_count, llm

    if llm is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        req_count += 1
        start_time = time.perf_counter()

        # Generate response
        result = llm.generate(
            prompt=item.prompt,
            max_length=item.max_length,
            temperature=item.temperature,
            do_sample=item.do_sample
        )

        latency = time.perf_counter() - start_time

        logger.info(f"Request #{req_count} | {latency:.2f}s | Prompt: {item.prompt[:50]}...")

        return GenerateResponse(
            response=result,
            latency=round(latency, 3),
            count=req_count,
            model_info="TinyLlama-1.1B + LoRA Fine-tuned"
        )

    except Exception as e:
        logger.error(f"Error during generation: {e}")
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


@app.post("/chat")
def chat(item: Prompt):
    """Chat endpoint dengan format yang lebih natural"""
    global req_count, llm

    if llm is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        req_count += 1
        start_time = time.perf_counter()

        # Generate response
        result = llm.generate(
            prompt=item.prompt,
            max_length=item.max_length,
            temperature=item.temperature,
            do_sample=item.do_sample
        )

        latency = time.perf_counter() - start_time

        logger.info(f"Chat #{req_count} | {latency:.2f}s")

        return {
            "user": item.prompt,
            "assistant": result,
            "latency": round(latency, 3),
            "count": req_count
        }

    except Exception as e:
        logger.error(f"Error during chat: {e}")
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


if __name__ == "__main__":
    # Jalankan server
    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Set False untuk production
        log_level="info"
    )