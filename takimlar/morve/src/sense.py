"""Read-only Linux sysfs inputs and system CPU utilization, no device configuration."""
from pathlib import Path
import math
import time

NS = 1_000_000_000
ZONES = ('soc_main0', 'soc_main1', 'soc_main2')
KEYS = ZONES + ('hdc2010_temp', 'hdc2010_rh', 'fan1')


def read(path):
    with path.open('r', encoding='ascii') as f:
        return f.read(128).strip()


def locate(root, pattern, attr, labels):
    for folder in sorted(root.glob(pattern)):
        try:
            if read(folder/attr) in labels:
                return folder
        except (OSError, ValueError):
            continue
    return None


def discover(root=Path('/sys')):
    hdc = locate(root, 'bus/iio/devices/iio?device*', 'name', ('hdc2010',))
    fan = locate(root, 'class/hwmon/hwmon*', 'name', ('pwmfan','pwm-fan'))
    sensors = {}
    for i, key in enumerate(KEYS):
        spec = {'unit': 'rpm' if i == 5 else ('%RH' if i == 4 else 'degC'),
                'scale':'1', 'offset':'0', 'factor':1 if i==5 else 0.001}
        sensors[key] = spec
        try:
            if key in ZONES:
                base = locate(root,'class/thermal/thermal_zone*','type',(f'main{i}-thermal',))
                value = 'temp'
            elif key == 'fan1':
                base, value = fan, 'fan1_input'
            else:
                base = hdc
                prefix = 'in_temp' if i==3 else 'in_humidityrelative'
                value = prefix + '_raw'
            if base is None:
                raise ValueError('missing device')
            spec['path'] = str(base/value)
            if i in (3,4):
                spec['scale'] = read(base/(prefix+'_scale'))
                try:
                    spec['offset'] = read(base/(prefix+'_offset'))
                except FileNotFoundError:
                    if i != 4:
                        raise
                    spec['implicit_zero'] = True
                if not math.isfinite(float(spec['offset'])) or not 0 < float(spec['scale']) < math.inf:
                    raise ValueError('bad IIO calibration')
        except (ValueError,OSError) as exc:
            spec['error'] = str(exc)
    return sensors


def cpu_counters(path=Path('/proc/stat')):
    try:
        tag,*values = read(path).splitlines()[0].split()
        nums = [int(s) for s in values[:8]]
        if tag == 'cpu' and len(nums) == 8:
            return sum(nums), nums[3]+nums[4]
    except (IndexError,ValueError,OSError):
        pass


def cpu_percent(prev, cur):
    if prev and cur:
        total = cur[0]-prev[0]
        idle = cur[1]-prev[1]
        if total > 0 and 0 <= idle <= total:
            return round(100*(total-idle)/total, 2)
    return None


def sample(specs, t, prev_cpu, late=False):
    ns = time.time_ns()
    row = dict(t=t, ns=ns, raw={}, errors={}, read_ns={})
    for key, spec in specs.items():
        row[key] = row['raw'][key] = None
        row['read_ns'][key] = time.time_ns()
        try:
            if late or 'error' in spec:
                raise ValueError('missed second' if late else spec['error'])
            raw = int(read(Path(spec['path'])))
            row['raw'][key] = raw
            result = (raw+float(spec['offset']))*float(spec['scale'])*spec['factor']
            if not math.isfinite(result):
                raise ValueError("nonfinite")
            row[key] = result
        except (ValueError, OSError, OverflowError) as exc:
            row['errors'][key] = str(exc)
    now_cpu = cpu_counters()
    row['cpu_pct'] = None if late else cpu_percent(prev_cpu,now_cpu)
    return row, now_cpu


def stream(specs, duration=None):
    start = time.monotonic_ns()
    prev = None
    n = 0
    while duration is None or n<duration:
        due = start + n*NS
        left = due - time.monotonic_ns()
        if left > 0:
            time.sleep(left/NS)
        actual = time.monotonic_ns()
        row, prev = sample(specs, n, prev, actual-due>=NS)
        row['elapsed_ns'] = actual-start
        yield row
        n += 1
    left = start + n*NS - time.monotonic_ns()
    if left > 0:
        time.sleep(left/NS)
