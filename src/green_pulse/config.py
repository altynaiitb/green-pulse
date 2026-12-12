"""Project-wide constants: paths, stations, alert levels, splits and seeds."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/501/"
    "beijing+multi+site+air+quality+data.zip"
)

# Approximate station coordinates (lat, lon), compiled from public descriptions of the
# Beijing Municipal Environmental Monitoring Center network. Accuracy is about 1 km,
# which is enough for distance-based sparsity features (stations are 4-30 km apart).
STATIONS: dict[str, tuple[float, float]] = {
    "Aotizhongxin": (39.982, 116.397),
    "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339),
    "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628),
    "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287),
    "Wanshouxigong": (39.878, 116.352),
}
STATION_NAMES = list(STATIONS)

# A row is "sparse" when the mean distance to its 3 nearest available sensors exceeds this.
SPARSE_KM = 15.0

# PM2.5 24-h breakpoints of the Chinese AQI standard (HJ 633-2012), in ug/m3.
ALERT_THRESHOLDS = (75.0, 150.0, 250.0)
ALERT_LABELS = (
    "0 - good (<=75)",
    "1 - polluted (75-150)",
    "2 - heavy (150-250)",
    "3 - severe (>250)",
)

# Chronological split: the last 12 months are never seen during training.
TEST_START = "2016-03-01"

# Beijing central heating season (approximate): 15 Nov - 15 Mar.
HEATING_START = (11, 15)
HEATING_END = (3, 15)

SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 1000
