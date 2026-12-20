"""Uçtan uca: simülasyon -> öznitelik/etiket -> eğitim/değerlendirme -> O1 dışa aktarma -> doğrulama."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent
for step in ["step1_simulate.py", "step2_train_eval.py", "step3_export.py",
             "step4_comms_sim.py", "step5_comms_summary.py"]:
    print(f"\n===== {step} =====", flush=True)
    subprocess.run([sys.executable, step], cwd=ROOT, check=True)
print("\n===== o1_export/infer_example.py =====", flush=True)
subprocess.run([sys.executable, "infer_example.py"], cwd=ROOT / "o1_export", check=True)
