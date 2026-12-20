import math


class SensorGuard:
    def __init__(self):
        self.last_timestamp = None
        self.accepted = 0
        self.rejected = 0
        self.timing_faults = 0

    def validate(self, temperature, humidity, timestamp):
        faults = []

        if not math.isfinite(temperature):
            faults.append("INVALID_TEMPERATURE")
        elif not -40 <= temperature <= 125:
            faults.append("TEMPERATURE_OUT_OF_RANGE")

        if not math.isfinite(humidity):
            faults.append("INVALID_HUMIDITY")
        elif not 0 <= humidity <= 100:
            faults.append("HUMIDITY_OUT_OF_RANGE")

        if not math.isfinite(timestamp):
            faults.append("INVALID_TIMESTAMP")
        else:
            if self.last_timestamp is not None:
                gap = timestamp - self.last_timestamp

                if not 1.0 <= gap <= 3.0:
                    faults.append("SAMPLING_GAP")
                    self.timing_faults += 1

            self.last_timestamp = timestamp

        if faults:
            self.rejected += 1
        else:
            self.accepted += 1

        return faults

    def report(self):
        total = self.accepted + self.rejected

        return {
            "accepted": self.accepted,
            "rejected": self.rejected,
            "timing_faults": self.timing_faults,
            "valid_data_percent": (
                100 * self.accepted / total
                if total else None
            )
        }
