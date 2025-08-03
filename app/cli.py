# app/cli.py
import time, textwrap
from rich import print
from model_loader import get_llm

llm = get_llm()
print("[bold green]Local LLM ready! type 'exit' to quit.[/bold green]")

while True:
    prompt = input(">> ")
    if prompt.lower() in {"exit", "quit"}:
        break
    start = time.perf_counter()
    response = llm(prompt)
    t = time.perf_counter() - start
    print(textwrap.fill(response, 100))
    print(f"[cyan]⏱  {t:.2f}s[/cyan]")
