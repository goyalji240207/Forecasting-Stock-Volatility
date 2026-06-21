from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, RANDOM_SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate sample stock-like CSV data.")
    parser.add_argument("--output", default=DATA_DIR / "sample_stock.csv")
    parser.add_argument("--days", type=int, default=1200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=args.days)

    low_vol = rng.normal(0.0004, 0.012, args.days // 2)
    high_vol = rng.normal(-0.0001, 0.026, args.days - len(low_vol))
    returns = np.concatenate([low_vol, high_vol])
    close = 100 * np.exp(np.cumsum(returns))
    volume = rng.integers(1_000_000, 8_000_000, args.days)

    df = pd.DataFrame({"Date": dates, "Close": close, "Volume": volume})
    df.to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
