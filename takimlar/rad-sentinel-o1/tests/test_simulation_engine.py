"""Sentetik akışın yeniden üretilebilirliğini ve hata ayrımını denetler."""

from dataclasses import replace
from itertools import islice
import random

from simulation.engine import EnvironmentalSensorSimulator, Fault, parse_timestamp


def test_seed_reproduces_the_same_prefix_across_runs_and_lengths():
    simulator = EnvironmentalSensorSimulator(seed=42)
    reference = list(simulator.generate(12))
    assert len(reference) == 12
    assert list(simulator.generate(12)) == reference
    assert list(islice(simulator.generate(1000), 12)) == reference
    assert list(EnvironmentalSensorSimulator(seed=42).generate(12)) == reference
    other = list(EnvironmentalSensorSimulator(seed=43).generate(12))
    assert [s.temperature_c for s in other] != [s.temperature_c for s in reference]


def test_simulation_is_independent_of_global_random_state():
    original = random.getstate()
    try:
        random.seed(1)
        before = random.getstate()
        first = list(EnvironmentalSensorSimulator(seed=0).generate(10))
        assert random.getstate() == before
        random.seed(2)
        assert list(EnvironmentalSensorSimulator(seed=0).generate(10)) == first
    finally:
        random.setstate(original)


def test_offset_and_fractional_interval_produce_exact_utc_timestamps():
    local = parse_timestamp("2026-01-01T03:00:00+03:00")
    utc = parse_timestamp("2026-01-01T00:00:00Z")
    stream = list(EnvironmentalSensorSimulator(seed=7, start=local, interval=0.125).generate(3))
    assert stream == list(EnvironmentalSensorSimulator(seed=7, start=utc, interval=0.125).generate(3))
    assert [sample.timestamp for sample in stream] == [
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:00.125000+00:00",
        "2026-01-01T00:00:00.250000+00:00",
    ]


def test_synthetic_origin_and_status_variation():
    samples = list(EnvironmentalSensorSimulator(seed=17).generate(256))
    assert [s.sequence for s in samples] == list(range(1, 257))
    assert {s.data_origin for s in samples} == {"synthetic"}
    assert {s.device_status for s in samples} == {"ok", "low_battery"}
    assert {s.source_status for s in samples} == {"online", "delayed"}
    assert all(0 <= s.humidity_pct <= 100 for s in samples)


def test_four_faults_leave_original_records_and_next_samples_intact():
    simulator = EnvironmentalSensorSimulator(seed=22, interval=2.5)
    baseline = list(simulator.generate(8))
    plan = {2: Fault.MISSING, 3: Fault.DUPLICATE, 4: Fault.WRONG_TYPE, 5: Fault.TIMESTAMP}
    originals = []
    simulated = []
    for sample in simulator.generate(8):
        originals.append(sample)
        simulated.extend(simulator.apply_fault(sample, plan.get(sample.sequence)))

    assert originals == baseline
    assert simulated == [
        baseline[0],
        baseline[2],
        baseline[2],
        replace(baseline[3], temperature_c="invalid"),
        replace(baseline[4], timestamp=baseline[2].timestamp),
        *baseline[5:],
    ]
    assert all(sample.data_origin == "synthetic" for sample in simulated)
