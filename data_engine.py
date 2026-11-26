import os
import numpy as np
import pandas as pd


def generate_sine_wave_csv(filename="sine_wave_data.csv", num_samples=1000):
    time = np.linspace(0, 10, num_samples)
    values = np.sin(2 * np.pi * 1 * time)  # 1 Hz sine wave
    df = pd.DataFrame({"Timestamp": time, "SensorValue": values})
    df.to_csv(filename, index=False)
    print(f"Successfully generated {filename}")


def generate_all_sample_datasets(output_dir=".", seed=42):
    """Generate diverse synthetic sensor CSVs in the project root alongside sine_wave_data.csv."""
    if output_dir and output_dir != ".":
        os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    generated = []

    # 1. Thermal / Temperature sensor (slow curve + light measurement noise)
    t1 = np.linspace(0.0, 60.0, 1000)
    y1 = 24.0 + 4.5 * np.sin(2 * np.pi * t1 / 60.0 - 0.5) + rng.normal(0.0, 0.08, len(t1))
    p1 = os.path.join(output_dir, "temperature_sensor_data.csv")
    pd.DataFrame({"Timestamp": t1, "SensorValue": y1}).to_csv(p1, index=False)
    generated.append(p1)

    # 2. Multi-harmonic accelerometer vibration (4 Hz + 11 Hz + tiny jitter)
    t2 = np.linspace(0.0, 5.0, 1000)
    y2 = (
        0.8 * np.sin(2 * np.pi * 4.0 * t2)
        + 0.35 * np.cos(2 * np.pi * 11.0 * t2)
        + rng.normal(0.0, 0.03, len(t2))
    )
    p2 = os.path.join(output_dir, "accelerometer_vibration_data.csv")
    pd.DataFrame({"Timestamp": t2, "SensorValue": y2}).to_csv(p2, index=False)
    generated.append(p2)

    # 3. Non-periodic Li-ion battery discharge curve (4.2V -> ~3.3V)
    t3 = np.linspace(0.0, 120.0, 800)
    frac = t3 / 120.0
    y3 = 4.2 - 0.55 * frac - 0.35 * (frac ** 4) + 0.015 * np.sin(2 * np.pi * 0.1 * t3)
    p3 = os.path.join(output_dir, "battery_discharge_data.csv")
    pd.DataFrame({"Timestamp": t3, "SensorValue": y3}).to_csv(p3, index=False)
    generated.append(p3)

    # 4. Synthetic ECG-like heartbeat pulses (~1.2 Hz / 72 BPM)
    t4 = np.linspace(0.0, 5.0, 1000)
    phase = (t4 * 1.2) % 1.0
    y4 = (
        0.12 * np.exp(-((phase - 0.20) ** 2) / (2 * 0.020 ** 2))
        - 0.15 * np.exp(-((phase - 0.33) ** 2) / (2 * 0.008 ** 2))
        + 1.15 * np.exp(-((phase - 0.36) ** 2) / (2 * 0.010 ** 2))
        - 0.25 * np.exp(-((phase - 0.39) ** 2) / (2 * 0.009 ** 2))
        + 0.28 * np.exp(-((phase - 0.56) ** 2) / (2 * 0.035 ** 2))
    )
    p4 = os.path.join(output_dir, "ecg_heartbeat_data.csv")
    pd.DataFrame({"Timestamp": t4, "SensorValue": y4}).to_csv(p4, index=False)
    generated.append(p4)

    # 5. PWM / Step control signal (0.5 Hz switching between 0V and 5V)
    t5 = np.linspace(0.0, 10.0, 600)
    y5 = np.where(np.sin(2 * np.pi * 0.5 * t5) >= 0.0, 5.0, 0.0)
    p5 = os.path.join(output_dir, "pwm_step_control_data.csv")
    pd.DataFrame({"Timestamp": t5, "SensorValue": y5}).to_csv(p5, index=False)
    generated.append(p5)

    # 6. Non-standard ISO-8601 multi-sensor CSV (for testing Smart CSV Schema Mapper)
    n6 = 500
    ts_iso = pd.date_range("2026-11-27T00:00:00Z", periods=n6, freq="100ms")
    t6 = np.arange(n6) * 0.1
    pressure_kpa = 101.3 + 1.8 * np.sin(2 * np.pi * 0.15 * t6) + rng.normal(0.0, 0.04, n6)
    humidity_pct = 52.0 + 4.0 * np.cos(2 * np.pi * 0.08 * t6)
    p6 = os.path.join(output_dir, "multi_sensor_iso_log.csv")
    pd.DataFrame(
        {
            "recorded_at": ts_iso.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "device_id": ["node-A"] * n6,
            "pressure_kpa": np.round(pressure_kpa, 4),
            "humidity_pct": np.round(humidity_pct, 4),
        }
    ).to_csv(p6, index=False)
    generated.append(p6)

    return generated


if __name__ == "__main__":
    paths = generate_all_sample_datasets()
    for p in paths:
        print(f"Generated: {p}")
