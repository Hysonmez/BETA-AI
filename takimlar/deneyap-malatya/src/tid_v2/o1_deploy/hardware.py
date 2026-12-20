"""T3 Gemstone O1 için donanım tetikleme (sim / UART / GPIO) modülü."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareAction:
    servo_angle: int | None
    green_led: bool
    red_led: bool
    buzzer: bool
    uart_cmd: str
    description: str


ACTION_MAP: dict[str, HardwareAction] = {
    "ac": HardwareAction(
        servo_angle=90,
        green_led=True,
        red_led=False,
        buzzer=False,
        uart_cmd="CMD:AC\n",
        description="Servo 90° (Açık), Yeşil LED AKTİF",
    ),
    "kapat": HardwareAction(
        servo_angle=0,
        green_led=False,
        red_led=False,
        buzzer=False,
        uart_cmd="CMD:KAPAT\n",
        description="Servo 0° (Kapalı), LED KAPALI",
    ),
    "acil": HardwareAction(
        servo_angle=None,
        green_led=False,
        red_led=True,
        buzzer=True,
        uart_cmd="CMD:ACIL\n",
        description="Kırmızı Uyarı LED + Buzzer AKTİF",
    ),
}


class HardwareController:
    """Servo, LED ve buzzer komutlarını güvenli sim/uart/gpio üzerinden yönetir."""

    def __init__(
        self,
        mode: str = "sim",
        uart_port: str = "/dev/ttyUSB0",
        uart_baud: int = 115200,
    ) -> None:
        self.mode = mode
        self.uart_port = uart_port
        self.uart_baud = int(uart_baud)
        self._serial: Any = None
        self.last_status: str = "" if self.mode == "none" else "Donanım beklemede"

        if self.mode == "uart":
            self._init_uart()

    def _init_uart(self) -> None:
        try:
            import serial  # type: ignore

            self._serial = serial.Serial(self.uart_port, self.uart_baud, timeout=0.5)
            print(f"[DONANIM] UART açıldı: {self.uart_port} @ {self.uart_baud}", flush=True)
        except Exception as exc:
            print(
                f"[UYARI] UART açılamadı ({self.uart_port}: {exc}). 'sim' moduna düşüldü.",
                flush=True,
            )
            self.mode = "sim"
            self._serial = None

    def trigger(self, label: str) -> bool:
        """Etiket ACTION_MAP içindeyse donanım komutunu uygular ve True döndürür."""
        if self.mode == "none":
            return False
        action = ACTION_MAP.get(label)
        if action is None:
            return False

        if self.mode == "uart" and self._serial is not None:
            try:
                self._serial.write(action.uart_cmd.encode("utf-8"))
                self._serial.flush()
                self.last_status = f"UART -> {action.uart_cmd.strip()} ({action.description})"
                print(f"[DONANIM:UART] {label} => {action.description}", flush=True)
                return True
            except Exception as exc:
                print(f"[UYARI] UART yazma hatası ({exc}), sim moduna düşüldü.", flush=True)

        if self.mode == "gpio":
            if self._try_linux_gpio(action):
                self.last_status = f"GPIO -> {action.description}"
                print(f"[DONANIM:GPIO] {label} => {action.description}", flush=True)
                return True

        self.last_status = f"SIM -> {action.description}"
        print(f"[DONANIM:SIM] '{label}' => {action.description}", flush=True)
        return True

    def _try_linux_gpio(self, action: HardwareAction) -> bool:
        try:
            import gpiod  # type: ignore  # noqa: F401
        except ImportError:
            print("[UYARI] 'gpiod' bulunamadı; simülasyon çıktısı veriliyor.", flush=True)
            return False
        # Pin haritanıza göre gpiod / sysfs PWM sürme kodunu burada özelleştirin.
        return True

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
