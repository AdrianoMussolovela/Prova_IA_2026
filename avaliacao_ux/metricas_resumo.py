import csv
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "questionario_ux.csv"
LOGS_DIR = BASE / "logs"


def resumir_questionario() -> None:
    if not CSV_PATH.exists():
        print("Sem questionario_ux.csv")
        return
    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    validas = [r for r in rows if r.get("clareza_1_5")]
    if not validas:
        print("Questionário sem respostas preenchidas.")
        return
    for campo in ["clareza_1_5", "utilidade_feedback_1_5", "satisfacao_geral_1_5"]:
        vals = [float(r[campo]) for r in validas if r.get(campo)]
        if vals:
            print(f"Média {campo}: {mean(vals):.2f}")


def resumir_logs() -> None:
    if not LOGS_DIR.exists():
        print("Sem logs ainda.")
        return
    latencias = []
    for p in LOGS_DIR.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item.get("latencia_s"), (int, float)):
                latencias.append(float(item["latencia_s"]))
    if latencias:
        print(f"Interações registadas: {len(latencias)} | Latência média: {mean(latencias):.2f}s")
    else:
        print("Logs sem latências registadas.")


if __name__ == "__main__":
    resumir_questionario()
    resumir_logs()
