# launcher.py
import subprocess
import sys
import time
import requests
import threading
import os
from pathlib import Path


def check_api_status(max_retries=30, delay=2):
    """Check if API is running"""
    for i in range(max_retries):
        try:
            response = requests.get("http://127.0.0.1:8000/health", timeout=5)
            if response.status_code == 200:
                print("✅ API is ready!")
                return True
        except requests.exceptions.RequestException:
            pass

        print(f"⏳ Waiting for API... ({i + 1}/{max_retries})")
        time.sleep(delay)

    return False


def start_api():
    """Start the API server"""
    print("🚀 Starting API server...")

    # Check if model exists
    model_path = Path("models/tinyllama-qa-long-lora")
    if not model_path.exists():
        print("❌ Model not found! Please run fine-tuning first.")
        print("Expected path: models/tinyllama-qa-long-lora/")
        return None

    try:
        # Start API server
        api_process = subprocess.Popen([
            sys.executable, "-m", "app.api"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        print(f"📡 API server started with PID: {api_process.pid}")

        # Wait for API to be ready
        if check_api_status():
            return api_process
        else:
            print("❌ API failed to start properly")
            api_process.terminate()
            return None

    except Exception as e:
        print(f"❌ Error starting API: {e}")
        return None


def start_streamlit():
    """Start Streamlit UI"""
    print("🎨 Starting Streamlit UI...")

    try:
        streamlit_process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "app/ui.py",
            "--server.port", "8501",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ])

        print(f"🖥️  Streamlit UI started with PID: {streamlit_process.pid}")
        print("🌐 UI available at: http://localhost:8501")

        return streamlit_process

    except Exception as e:
        print(f"❌ Error starting Streamlit: {e}")
        return None


def main():
    """Main launcher function"""
    print("🤖 TinyLlama Fine-tuned Model Launcher")
    print("=" * 50)

    # Check dependencies
    try:
        import streamlit
        import fastapi
        import transformers
        import peft
        print("✅ All dependencies found")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install requirements:")
        print("pip install streamlit fastapi uvicorn transformers peft torch")
        return

    api_process = None
    streamlit_process = None

    try:
        # Start API server
        api_process = start_api()
        if not api_process:
            print("❌ Failed to start API server")
            return

        # Start Streamlit UI
        streamlit_process = start_streamlit()
        if not streamlit_process:
            print("❌ Failed to start Streamlit UI")
            if api_process:
                api_process.terminate()
            return

        print("\n" + "=" * 50)
        print("🎉 Both services are running!")
        print("📡 API: http://localhost:8000")
        print("🖥️  UI: http://localhost:8501")
        print("=" * 50)
        print("\n📋 Available API endpoints:")
        print("  - GET  /health     - Health check")
        print("  - GET  /stats      - Statistics")
        print("  - POST /generate   - Generate text")
        print("  - POST /chat       - Chat interface")
        print("\n💡 Tips:")
        print("  - Use Ctrl+C to stop both services")
        print("  - Check logs below for any issues")
        print("  - API logs will appear here")
        print("\n⏳ Press Ctrl+C to stop...")

        # Wait for processes
        while True:
            time.sleep(1)

            # Check if processes are still running
            if api_process.poll() is not None:
                print("❌ API process ended unexpectedly")
                break

            if streamlit_process.poll() is not None:
                print("❌ Streamlit process ended unexpectedly")
                break

    except KeyboardInterrupt:
        print("\n🛑 Stopping services...")

    finally:
        # Cleanup
        if api_process:
            print("🔄 Stopping API server...")
            api_process.terminate()
            api_process.wait()

        if streamlit_process:
            print("🔄 Stopping Streamlit UI...")
            streamlit_process.terminate()
            streamlit_process.wait()

        print("✅ All services stopped")


if __name__ == "__main__":
    main()