"""Vurucu kontrolü: kart USB seri üzerinden Arduino/ESP32'ye 'V' yollar, mikrodenetleyici
servo/solenoidi bir kez çalıştırıp 'OK' döner (bkz. arduino/vurucu/vurucu.ino)."""
import time


class SeriVurucu:
    def __init__(self, port, baud=115200):
        import serial  # pyserial
        self.s = serial.Serial(port, baud, timeout=2)
        time.sleep(2.0)                     # Arduino seri açılınca yeniden başlar
        self.s.reset_input_buffer()

    def __call__(self):
        self.s.write(b"V\n")

    def bekle(self):
        """Vuruş tamamlanınca gelen 'OK'u bekle (servo geri çekilsin)."""
        return self.s.readline().strip() == b"OK"

    def kapat(self):
        self.s.close()


def olustur(arg):
    """'el' / None -> el ile vuruş (None), aksi halde seri port adı (/dev/ttyACM0, COM3 ...)."""
    if not arg or arg == "el":
        return None
    return SeriVurucu(arg)
