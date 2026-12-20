"""UAVid veri setini HuggingFace'ten veri/ham klasörüne indirir (yaklaşık 6,5 GB).
Yarıda kesilirse aynı komutu tekrar çalıştırın, kaldığı yerden devam eder."""
from huggingface_hub import snapshot_download
snapshot_download("dronefreak/UAVid-2020", repo_type="dataset", local_dir="veri/ham")
print("İndirme bitti: veri/ham")
