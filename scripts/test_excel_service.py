
"""
CommercePilot AI - Excel Service Tests.

Uses temporary workbook copies for write tests.
Production demo data remains unchanged.
"""

import shutil
import tempfile

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from filelock import FileLock, Timeout

from services.excel_service import (
    ExcelService,
    ExcelServiceError,
    excel_service
)


ROOT = Path(__file__).resolve().parent.parent


def main():

    print("=" * 55)
    print("COMMERCEPILOT AI - EXCEL SERVICE TEST")
    print("=" * 55)

    # Test 1: Read actual datasets
    expected = {
        "products.xlsx": 100,
        "customers.xlsx": 50,
        "orders.xlsx": 250,
        "cart.xlsx": 0
    }

    for filename, count in expected.items():

        records = excel_service.read_records(filename)

        assert len(records) == count, (
            f"Unexpected count for {filename}"
        )

        print(f"PASS: {filename} - {len(records)} records")

    # Test 2: Reject unauthorized file paths
    try:
        excel_service.read_records("../.env")
    except ExcelServiceError:
        print("PASS: Unauthorized file access blocked")
    else:
        raise AssertionError("Unauthorized path accepted")

    # Test writes using temporary data
    with tempfile.TemporaryDirectory() as temp:

        temp_dir = Path(temp)

        shutil.copy2(
            ROOT / "data" / "cart.xlsx",
            temp_dir / "cart.xlsx"
        )

        service = ExcelService(temp_dir)

        # Test 3: Add a temporary cart entry
        def add_item(records):

            records.append({
                "customer_id": "CUST-001",
                "product_id": "PROD-001",
                "quantity": 2,
                "unit_price": 15000
            })

            return "Item added"

        result = service.update_records(
            "cart.xlsx",
            add_item
        )

        assert result == "Item added"

        cart = service.read_records("cart.xlsx")

        assert len(cart) == 1
        assert cart[0]["quantity"] == 2

        print("PASS: Atomic cart write")

        # Test 4: Concurrent quantity increments
        def increment(amount):

            def update(records):
                records[0]["quantity"] += amount

            service.update_records(
                "cart.xlsx",
                update
            )

        with ThreadPoolExecutor(max_workers=2) as pool:

            request_a = pool.submit(increment, 3)
            request_b = pool.submit(increment, 4)

            request_a.result()
            request_b.result()

        cart = service.read_records("cart.xlsx")

        assert len(cart) == 1
        assert cart[0]["quantity"] == 9

        print("PASS: Concurrent updates - quantity = 9")
        print("PASS: No duplicate cart rows")

        # Test 5: Verify lock exclusivity
        lock_path = str(temp_dir / "cart.xlsx") + ".lock"

        with FileLock(lock_path):

            try:
                with FileLock(lock_path, timeout=0.2):
                    raise AssertionError(
                        "Second lock unexpectedly acquired"
                    )

            except Timeout:
                print("PASS: File lock exclusivity")

        # Test 6: Failed update must not persist
        def invalid_update(records):

            records[0]["quantity"] = 999

            raise ValueError("Simulated failure")

        try:
            service.update_records(
                "cart.xlsx",
                invalid_update
            )
        except ExcelServiceError:
            pass
        else:
            raise AssertionError(
                "Expected update failure"
            )

        cart = service.read_records("cart.xlsx")

        assert cart[0]["quantity"] == 9

        print("PASS: Failed update did not modify workbook")

        # Test 7: Reject incorrect record schema
        def invalid_schema(records):

            records.append({"invalid_column": "test"})

        try:
            service.update_records(
                "cart.xlsx",
                invalid_schema
            )
        except ExcelServiceError:
            pass
        else:
            raise AssertionError(
                "Invalid schema was accepted"
            )

        assert len(service.read_records("cart.xlsx")) == 1

        print("PASS: Invalid record schema rejected")

    # Test 8: Original cart remains empty
    original_cart = excel_service.read_records(
        "cart.xlsx"
    )

    assert len(original_cart) == 0

    print("PASS: Original cart remains empty")

    print("=" * 55)
    print("SUCCESS: ALL EXCEL SERVICE TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
