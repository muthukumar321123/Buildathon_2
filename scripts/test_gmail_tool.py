
"""
CommercePilot AI - Gmail Tool Regression Tests.

Uses mocked SMTP connections and temporary history.
No real emails are sent during these tests.
"""

import json
import os
import tempfile

from pathlib import Path
from unittest.mock import patch

from crewai.tools import BaseTool

from services.gmail_service import gmail_service
from tools.gmail_tool import GmailEscalationTool


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - GMAIL TOOL TESTS")
    print("=" * 60)

    summary = (
        "Customer requires human assistance "
        "with an unresolved laptop issue."
    )

    # TEST 1: CrewAI tool registration
    tool = GmailEscalationTool(
        customer_id="CUST-001",
        authorized=True
    )

    assert isinstance(tool, BaseTool)
    assert tool.name == "escalate_to_support_team"

    print("PASS 01: CrewAI tool registration")

    # TEST 2: Input schema
    assert set(
        tool.args_schema.model_fields
    ) == {"issue_summary"}

    print("PASS 02: Tool input schema verified")

    # TEST 3: Sensitive data redaction
    redacted = gmail_service.redact(
        "password: demo123 "
        "OTP: 123456 "
        "Email: customer@example.com "
        "API key: sk-test1234567890 "
        "Card: 4111111111111111"
    )

    for secret in [
        "demo123",
        "123456",
        "customer@example.com",
        "sk-test1234567890",
        "4111111111111111"
    ]:
        assert secret not in redacted

    print("PASS 03: Sensitive information redacted")

    with tempfile.TemporaryDirectory() as temp:

        runtime_dir = Path(temp)
        history_file = runtime_dir / "escalations.json"

        with (
            patch(
                "services.gmail_service.RUNTIME_DIR",
                runtime_dir
            ),
            patch(
                "services.gmail_service.HISTORY_FILE",
                history_file
            ),
            patch.dict(
                os.environ,
                {
                    "GMAIL_SENDER": "sender@example.com",
                    "GMAIL_APP_PASSWORD": "mock-password",
                    "SUPPORT_TEAM_EMAIL": "support@example.com"
                }
            ),
            patch(
                "services.gmail_service.smtplib.SMTP_SSL"
            ) as mock_smtp
        ):

            smtp = (
                mock_smtp.return_value
                .__enter__.return_value
            )

            smtp.send_message.return_value = {}

            # TEST 4: Unauthorized escalation
            blocked_tool = GmailEscalationTool(
                customer_id="CUST-001",
                authorized=False
            )

            blocked = json.loads(
                blocked_tool.run(
                    issue_summary=summary
                )
            )

            assert not blocked["success"]
            assert not blocked["sent"]
            mock_smtp.assert_not_called()

            print("PASS 04: Unauthorized escalation blocked")

            # TEST 5: Authorized escalation
            result = json.loads(
                tool.run(issue_summary=summary)
            )

            assert result["success"]
            assert result["sent"]
            smtp.send_message.assert_called_once()

            print("PASS 05: Authorized escalation successful")

            # TEST 6: Duplicate prevention
            duplicate = json.loads(
                tool.run(issue_summary=summary)
            )

            assert duplicate["success"]
            assert not duplicate["sent"]
            assert duplicate["duplicate"]
            smtp.send_message.assert_called_once()

            print("PASS 06: Duplicate escalation prevented")

            # TEST 7: Fixed recipient
            email = smtp.send_message.call_args.args[0]

            assert email["To"] == "support@example.com"
            assert email["From"] == "sender@example.com"

            print("PASS 07: Fixed support recipient verified")

            # TEST 8: Invalid customer ID
            invalid = gmail_service.send_escalation(
                "INVALID",
                summary
            )

            assert not invalid["success"]
            assert not invalid["sent"]

            print("PASS 08: Invalid customer ID rejected")

            # TEST 9: SMTP failure handling
            smtp.send_message.side_effect = (
                ConnectionError("Simulated failure")
            )

            failure = json.loads(
                tool.run(
                    issue_summary="Different unresolved issue."
                )
            )

            assert not failure["success"]
            assert not failure["sent"]

            print("PASS 09: SMTP failure handled safely")

            # TEST 10: Escalation history
            history = json.loads(
                history_file.read_text(
                    encoding="utf-8"
                )
            )

            assert len(history) == 1

            record = next(iter(history.values()))

            assert record["customer_id"] == "CUST-001"
            assert "sent_at" in record

            print("PASS 10: Escalation history verified")

    print("=" * 60)
    print("SUCCESS: ALL 10 GMAIL TOOL TESTS PASSED")
    print("No real emails sent during automated testing.")
    print("=" * 60)


if __name__ == "__main__":
    main()
