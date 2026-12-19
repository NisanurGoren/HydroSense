from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW = Path("data/raw")
OUTPUT = Path("artifacts/02")

FS = 100
N = 6000

LABELS = {
    0: "Kacak yok",
    1: "Zayif kacak",
    2: "Siddetli kacak",
}

COLORS = {
    0: "#2878B5",
    1: "#E69F00",
    2: "#C43C39",
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    splits = pd.read_csv("artifacts/splits.csv")
    development = splits[splits["fold"] >= 0]

    selected = {}

    for class_id in LABELS:
        rows = development[development["y"] == class_id]
        selected[class_id] = int(
            rows.sort_values("cycle_id").iloc[0]["cycle_id"]
        )

    ps1 = np.loadtxt(
        RAW / "PS1.txt",
        delimiter="\t",
        ndmin=2
    )

    if ps1.shape != (2205, N):
        raise ValueError(f"PS1 boyutu hatalı: {ps1.shape}")

    if not np.isfinite(ps1).all():
        raise ValueError("PS1 verisinde NaN veya sonsuz değer var.")

    time = np.arange(N) / FS
    frequencies = np.fft.rfftfreq(N, d=1 / FS)
    window = np.hanning(N)

    signals = {
        class_id: ps1[cycle_id]
        for class_id, cycle_id in selected.items()
    }

    # Zaman grafiği
    fig, ax = plt.subplots(figsize=(12, 5))

    for class_id, signal in signals.items():
        ax.plot(
            time,
            signal,
            label=LABELS[class_id],
            color=COLORS[class_id],
            linewidth=0.8
        )

    ax.set_title("PS1 - Time Domain Comparison")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pressure (raw units)")
    ax.set_xlim(0, 60)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT / "ps1_time.png", dpi=300)
    plt.close(fig)

    # Frekans grafiği
    fig, ax = plt.subplots(figsize=(12, 5))

    for class_id, signal in signals.items():
        centered = signal - np.mean(signal)
        spectrum = np.abs(np.fft.rfft(centered * window))

        amplitude = 2 * spectrum / np.sum(window)
        amplitude[0] = 0

        dominant_index = np.argmax(amplitude[1:]) + 1
        dominant_hz = frequencies[dominant_index]

        rms = np.sqrt(np.mean(signal ** 2))

        print(
            f"{LABELS[class_id]} | "
            f"Cycle: {selected[class_id]} | "
            f"Dominant frequency: {dominant_hz:.4f} Hz | "
            f"RMS: {rms:.4f}"
        )

        ax.plot(
            frequencies,
            amplitude,
            label=LABELS[class_id],
            color=COLORS[class_id]
        )

    ax.set_title("PS1 - Frequency Domain Comparison")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, FS / 2)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT / "ps1_frequency.png", dpi=300)
    plt.close(fig)

    print("\nSelected cycles:", selected)
    print("Analysis completed.")
    print("Output directory:", OUTPUT.resolve())


if __name__ == "__main__":
    main()