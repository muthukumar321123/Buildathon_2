
"""
CommercePilot AI - Excel Service Layer.

Provides safe Excel reading, transactional updates,
file locking and atomic file replacement.
"""

import os
import tempfile

from pathlib import Path
from typing import Callable, Any

from filelock import FileLock, Timeout
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

ALLOWED_FILES = {
    "products.xlsx",
    "customers.xlsx",
    "orders.xlsx",
    "cart.xlsx",
}

LOCK_TIMEOUT = 10


class ExcelServiceError(Exception):
    """Custom exception for Excel operations."""


class ExcelService:

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir).resolve()

    def _get_path(self, filename: str) -> Path:
        """Validate the requested workbook."""

        if filename not in ALLOWED_FILES:
            raise ExcelServiceError(
                f"Workbook not allowed: {filename}"
            )

        path = self.data_dir / filename

        if not path.is_file():
            raise ExcelServiceError(
                f"Workbook not found: {filename}"
            )

        return path

    @staticmethod
    def _extract_records(worksheet) -> list[dict]:
        """Convert Excel rows into dictionaries."""

        rows = worksheet.iter_rows(values_only=True)

        headers = next(rows, None)

        if not headers:
            raise ExcelServiceError(
                "Workbook does not contain headers."
            )

        if (
            any(
                not isinstance(h, str) or not h.strip()
                for h in headers
            )
            or len(set(headers)) != len(headers)
        ):
            raise ExcelServiceError(
                "Invalid or duplicate column headers."
            )

        return [
            dict(zip(headers, row))
            for row in rows
            if any(value is not None for value in row)
        ]

    def read_records(self, filename: str) -> list[dict]:
        """Read records while holding the workbook lock."""

        path = self._get_path(filename)

        lock = FileLock(
            str(path) + ".lock",
            timeout=LOCK_TIMEOUT
        )

        try:
            with lock:
                workbook = load_workbook(
                    path,
                    read_only=True,
                    data_only=True
                )

                try:
                    return self._extract_records(
                        workbook.active
                    )
                finally:
                    workbook.close()

        except Timeout as exc:
            raise ExcelServiceError(
                f"Workbook is busy: {filename}"
            ) from exc

        except ExcelServiceError:
            raise

        except Exception as exc:
            raise ExcelServiceError(
                f"Unable to read {filename}: {exc}"
            ) from exc

    @staticmethod
    def _atomic_save(workbook, path: Path) -> None:
        """Save to a temporary file before replacing Excel."""

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.stem}_",
            suffix=".xlsx",
            dir=path.parent
        )

        os.close(fd)
        temp_path = Path(temp_name)

        try:
            workbook.save(temp_path)

            # Replace original only after successful save
            os.replace(temp_path, path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

    def update_records(
        self,
        filename: str,
        updater: Callable[[list[dict]], Any]
    ) -> Any:
        """
        Perform a locked read-modify-write transaction.

        The updater modifies the records list in place.
        Its return value is returned to the caller.
        """

        path = self._get_path(filename)

        lock = FileLock(
            str(path) + ".lock",
            timeout=LOCK_TIMEOUT
        )

        try:
            with lock:
                workbook = load_workbook(path)

                try:
                    worksheet = workbook.active

                    headers = [
                        cell.value for cell in worksheet[1]
                    ]

                    records = self._extract_records(
                        worksheet
                    )

                    # Execute business update under lock
                    result = updater(records)

                    # Validate record schema
                    for record in records:
                        if set(record) != set(headers):
                            raise ExcelServiceError(
                                "Record schema mismatch."
                            )

                    # Remove existing rows, retain headers
                    if worksheet.max_row > 1:
                        worksheet.delete_rows(
                            2,
                            worksheet.max_row - 1
                        )

                    # Write updated records
                    for record in records:
                        worksheet.append([
                            record[header]
                            for header in headers
                        ])

                    worksheet.auto_filter.ref = (
                        worksheet.dimensions
                    )

                    self._atomic_save(workbook, path)

                    return result

                finally:
                    workbook.close()

        except Timeout as exc:
            raise ExcelServiceError(
                f"Workbook is busy: {filename}"
            ) from exc

        except ExcelServiceError:
            raise

        except Exception as exc:
            raise ExcelServiceError(
                f"Unable to update {filename}: {exc}"
            ) from exc


# Shared service instance
excel_service = ExcelService(
    Path(
        os.getenv(
            "COMMERCEPILOT_DATA_DIR",
            str(DATA_DIR)
        )
    )
)