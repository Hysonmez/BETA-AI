import time
import csv
from pathlib import Path

sensor = None

for cihaz in Path("/sys/bus/iio/devices").glob("iio:device*"):
    if (cihaz / "name").read_text().strip() == "hdc2010":
        sensor = cihaz
        break

if sensor is None:
    raise RuntimeError("HDC2010 sensoru bulunamadi.")

def oku(dosya):
    return float((sensor / dosya).read_text().strip())

with open("sensor_verileri.csv", "w", newline="") as f:
    yazici = csv.writer(f)

    if f.tell() == 0:
        yazici.writerow(["zaman", "sicaklik", "nem"])

    for i in range(300):
        sicaklik = (
            oku("in_temp_raw") + oku("in_temp_offset")
        ) * oku("in_temp_scale") / 1000

        nem = (
            oku("in_humidityrelative_raw")
            * oku("in_humidityrelative_scale")
        ) / 1000

        zaman = time.strftime("%Y-%m-%d %H:%M:%S")

        yazici.writerow([zaman, sicaklik, nem])
        f.flush()

        print(f"{zaman} | {sicaklik:.2f} C | Nem: %{nem:.2f}")

        time.sleep(2)
