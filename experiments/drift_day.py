"""Plot one simulated day of hidden-parameter drift on the default device (docs/img/drift_day.png)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from qcal.sim import DriftingQPU

OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "drift_day.png"


def main(seed: int = 7, hours: float = 24.0) -> None:
    qpu = DriftingQPU.random(2, seed=seed)
    qpu.idle(hours * 3600)
    h = pd.DataFrame(qpu.history)
    h["hours"] = h.time_s / 3600
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for q, g in h.groupby("qubit"):
        axes[0].plot(g.hours, (g.f_q - g.f_q.iloc[0]) * 1e3, label=q)  # GHz -> MHz
        axes[1].plot(g.hours, g.t1 / 1e3, label=q)
        axes[2].plot(g.hours, 100 * (g.rabi_rate / g.rabi_rate.iloc[0] - 1), label=q)
        if g.tls.any():
            for ax in axes:
                ax.fill_between(
                    g.hours,
                    0,
                    1,
                    where=g.tls > 0,
                    transform=ax.get_xaxis_transform(),
                    color="0.85",
                    zorder=0,
                    label=f"{q} TLS on" if ax is axes[0] else None,
                )
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v * 1e3:.0f} kHz")
    axes[0].set_ylabel("frequency shift")
    axes[1].set_ylabel("T1 (us)")
    axes[2].set_ylabel("drive strength (%)")
    axes[2].set_xlabel("time (hours)")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    fig.suptitle(f"Hidden drift of the virtual device over {hours:.0f} h (seed {seed})")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
