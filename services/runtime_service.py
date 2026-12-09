
"""
CommercePilot AI - Runtime Data Initialization.

Purpose:
- Preserve original synthetic Excel datasets.
- Create isolated application working copies.
- Prevent accidental overwriting of runtime data.
- Support safe initialization across processes.
"""

import shutil

from pathlib import Path
from filelock import FileLock


# Project root directory.
ROOT = Path(__file__).resolve().parent.parent


# Original Excel datasets.
SEED_DATA_DIR = ROOT / "data"


# Application working datasets.
RUNTIME_DATA_DIR = ROOT / "runtime" / "data"


# Required Excel workbooks.
WORKBOOKS = (
    "products.xlsx",
    "customers.xlsx",
    "orders.xlsx",
    "cart.xlsx"
)


def initialize_runtime_data():

    """
    Create runtime Excel workbooks if missing.

    Existing runtime workbooks are preserved.

    Returns:
        Path: Runtime data directory.
    """

    # Create the runtime directory.
    RUNTIME_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent simultaneous initialization.
    lock = FileLock(
        str(RUNTIME_DATA_DIR / "initialize.lock"),
        timeout=30
    )

    with lock:

        # Verify all seed files before copying.
        for filename in WORKBOOKS:

            source = SEED_DATA_DIR / filename

            if not source.is_file():

                raise FileNotFoundError(
                    f"Missing seed workbook: {filename}"
                )

        # Initialize missing runtime workbooks.
        for filename in WORKBOOKS:

            source = SEED_DATA_DIR / filename

            destination = RUNTIME_DATA_DIR / filename

            # Preserve existing application data.
            if not destination.exists():

                temporary = destination.with_suffix(
                    ".xlsx.tmp"
                )

                # Copy into a temporary file first.
                shutil.copy2(
                    source,
                    temporary
                )

                # Atomically move into final location.
                temporary.replace(destination)

    return RUNTIME_DATA_DIR
