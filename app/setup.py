"""
Setup Script untuk Install Dependencies
File: setup.py
"""

import subprocess
import sys
import os


def run_command(command):
    """Run command dan print output"""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ Success: {command}")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {command}")
        print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ diperlukan")
        return False

    print("✅ Python version OK")
    return True


def install_pytorch():
    """Install PyTorch"""
    print("\n=== Installing PyTorch ===")

    # Check if CUDA is available
    try:
        import torch
        if torch.cuda.is_available():
            print(f"CUDA sudah tersedia: {torch.cuda.get_device_name()}")
            return True
    except ImportError:
        pass

    # Install PyTorch
    commands = [
        # CPU version (fallback)
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu",

        # CUDA version (jika ada CUDA)
        # "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
    ]

    for cmd in commands:
        if run_command(cmd):
            break

    return True


def install_transformers_and_peft():
    """Install Transformers, PEFT, dan dependencies lainnya"""
    print("\n=== Installing Transformers & PEFT ===")

    packages = [
        "transformers>=4.21.0",
        "peft>=0.4.0",
        "datasets>=2.0.0",
        "accelerate>=0.20.0",
        "bitsandbytes",
        "scipy",
        "scikit-learn"
    ]

    for package in packages:
        run_command(f"pip install {package}")


def create_project_structure():
    """Create project directory structure"""
    print("\n=== Creating Project Structure ===")

    directories = [
        "app",
        "data",
        "models",
        "results",
        "logs"
    ]

    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
        print(f"✅ Created directory: {dir_name}")


def create_sample_data():
    """Create sample qa_lora.jsonl jika belum ada"""
    print("\n=== Creating Sample Data ===")

    data_file = "data/qa_lora.jsonl"

    if os.path.exists(data_file):
        print(f"✅ Data file sudah ada: {data_file}")
        return

    sample_data = [
        '{"prompt": "### User: Siapa penemu lampu pijar?\\n### Assistant:", "labels": "Thomas Alva Edison, seorang penemu dan pengusaha asal Amerika Serikat, berhasil mematenkan lampu pijar yang dapat digunakan secara komersial pada tahun 1879."}',
        '{"prompt": "### User: Ibukota Jepang?\\n### Assistant:", "labels": "Tokyo adalah ibu kota Jepang sekaligus pusat pemerintahan, ekonomi, dan budaya yang terletak di wilayah Kanto pada pulau Honshu."}',
        '{"prompt": "### User: Berapa hasil 7 x 8?\\n### Assistant:", "labels": "Hasil perkalian tujuh dikali delapan adalah lima puluh enam."}',
        '{"prompt": "### User: Apa nama sungai terpanjang di dunia?\\n### Assistant:", "labels": "Sungai Nil di Afrika, dengan panjang sekitar 6.650 kilometer, secara luas dianggap sebagai sungai terpanjang di dunia."}',
        '{"prompt": "### User: Tahun berapa Indonesia merdeka?\\n### Assistant:", "labels": "Indonesia memproklamasikan kemerdekaannya pada tanggal 17 Agustus 1945."}',
        '{"prompt": "### User: Siapa presiden pertama Indonesia?\\n### Assistant:", "labels": "Dr. (H.C.) Ir. Soekarno adalah presiden pertama Republik Indonesia, menjabat sejak tahun 1945 hingga 1967."}',
        '{"prompt": "### User: Unsur kimia dengan simbol Au?\\n### Assistant:", "labels": "Simbol kimia Au mewakili unsur emas, logam mulia berwarna kuning yang sangat dihargai karena kelangkaan dan sifatnya yang tidak mudah teroksidasi."}',
        '{"prompt": "### User: Planet terdekat dari matahari?\\n### Assistant:", "labels": "Merkurius adalah planet terdekat dengan matahari, dengan jarak rata‑rata sekitar 58 juta kilometer."}',
        '{"prompt": "### User: Bahasa resmi Brazil?\\n### Assistant:", "labels": "Portugis adalah bahasa resmi Brasil, satu‑satunya negara di Amerika Selatan yang menggunakan Portugis sebagai bahasa utama."}',
        '{"prompt": "### User: Gunung tertinggi di dunia?\\n### Assistant:", "labels": "Gunung Everest, yang berada di Pegunungan Himalaya pada perbatasan Nepal dan Tiongkok (Tibet), memiliki ketinggian sekitar 8.848 meter di atas permukaan laut."}'
    ]

    with open(data_file, 'w', encoding='utf-8') as f:
        for line in sample_data:
            f.write(line + '\n')

    print(f"✅ Created sample data: {data_file}")


def verify_installation():
    """Verify semua packages terinstall dengan benar"""
    print("\n=== Verifying Installation ===")

    packages_to_check = [
        'torch',
        'transformers',
        'peft',
        'datasets',
        'accelerate'
    ]

    all_good = True

    for package in packages_to_check:
        try:
            __import__(package)
            print(f"✅ {package} - OK")
        except ImportError:
            print(f"❌ {package} - FAILED")
            all_good = False

    if all_good:
        print("\n🎉 Semua packages berhasil terinstall!")

        # Check CUDA
        try:
            import torch
            if torch.cuda.is_available():
                print(f"🚀 CUDA tersedia: {torch.cuda.get_device_name()}")
            else:
                print("💻 Using CPU (CUDA tidak tersedia)")
        except:
            pass
    else:
        print("\n❌ Ada package yang gagal terinstall")

    return all_good


def print_next_steps():
    """Print langkah selanjutnya"""
    print("\n" + "=" * 60)
    print("🚀 SETUP SELESAI! LANGKAH SELANJUTNYA:")
    print("=" * 60)
    print("1. Jalankan training:")
    print("   python app/robust_finetune.py")
    print("")
    print("2. Evaluasi model:")
    print("   python app/eval_scores.py")
    print("")
    print("3. Test API:")
    print("   python app/api.py")
    print("")
    print("📁 Struktur project:")
    print("   ├── data/qa_lora.jsonl      # Dataset training")
    print("   ├── app/robust_finetune.py  # Script training")
    print("   ├── app/eval_scores.py      # Script evaluasi")
    print("   ├── models/                 # Model hasil training")
    print("   ├── results/                # Hasil evaluasi")
    print("   └── logs/                   # Training logs")
    print("=" * 60)


def main():
    """Main setup function"""
    print("🔧 TinyLlama Fine-tuning Setup")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        return

    # Install packages
    install_pytorch()
    install_transformers_and_peft()

    # Create project structure
    create_project_structure()
    create_sample_data()

    # Verify installation
    if verify_installation():
        print_next_steps()
    else:
        print("\n❌ Setup belum lengkap. Coba install manual:")
        print("pip install torch transformers peft datasets accelerate")


if __name__ == "__main__":
    main()