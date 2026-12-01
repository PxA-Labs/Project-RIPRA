"""Read the deployment contract shared with C (history excludes current row)."""
from pathlib import Path
import re
_header = (Path(__file__).resolve().parents[1] / "include/rippra/slope_contract.h").read_text()
SLOPE_HISTORY = int(re.search(r"#define SLOPE_HISTORY (\d+)", _header)[1])
SLOPE_LAYOUT = re.search(r'#define SLOPE_LAYOUT "([^"]+)"', _header)[1]
SLOPE_CONTRACT_VERSION = re.search(r'#define SLOPE_CONTRACT_VERSION "([^"]+)"', _header)[1]
