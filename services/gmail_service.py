
"""
CommercePilot AI - Gmail Escalation Service.

Features:
- Secure Gmail SMTP connection
- Fixed support team recipient
- Customer ID validation
- Sensitive information redaction
- Duplicate email prevention
- File locking and atomic history updates
- Safe error handling
"""

import os
import re
import ssl
import json
import hashlib
import smtplib

from pathlib import Path
from datetime import datetime, timezone
from email.message import EmailMessage

from dotenv import load_dotenv
from filelock import FileLock


ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

RUNTIME_DIR = ROOT / "runtime"

HISTORY_FILE = RUNTIME_DIR / "escalations.json"


class GmailService:

    @staticmethod
    def redact(text):

        """Redact common sensitive information."""

        text = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "[REDACTED EMAIL]",
            text
        )

        text = re.sub(
            r"\bsk-[A-Za-z0-9_-]{10,}\b",
            "[REDACTED API KEY]",
            text
        )

        text = re.sub(
            r"(?i)\b(password|otp|api[_ ]?key|cvv|pin)"
            r"\s*[:=]\s*\S+",
            r"\1: [REDACTED]",
            text
        )

        text = re.sub(
            r"(?<!\d)(?:\d[ -]?){10,19}(?!\d)",
            "[REDACTED NUMBER]",
            text
        )

        return text

    def send_escalation(
        self,
        customer_id,
        issue_summary
    ):

        """Send an escalation email."""

        if not isinstance(customer_id, str):

            return {
                "success": False,
                "sent": False,
                "message": "Invalid customer ID."
            }

        if not isinstance(issue_summary, str):

            return {
                "success": False,
                "sent": False,
                "message": "Invalid issue summary."
            }

        customer_id = customer_id.strip().upper()

        issue_summary = issue_summary.strip()

        if not re.fullmatch(
            r"CUST-\d{3}",
            customer_id
        ):

            return {
                "success": False,
                "sent": False,
                "message": "Invalid customer ID."
            }

        if not issue_summary or len(issue_summary) > 2000:

            return {
                "success": False,
                "sent": False,
                "message": "Invalid issue summary."
            }

        sender = os.getenv(
            "GMAIL_SENDER", ""
        ).strip()

        password = os.getenv(
            "GMAIL_APP_PASSWORD", ""
        ).replace(" ", "")

        recipient = os.getenv(
            "SUPPORT_TEAM_EMAIL", ""
        ).strip()

        if not all([sender, password, recipient]):

            return {
                "success": False,
                "sent": False,
                "message": (
                    "Gmail credentials are not configured."
                )
            }

        safe_summary = self.redact(issue_summary)

        normalized_summary = " ".join(
            safe_summary.casefold().split()
        )

        fingerprint = hashlib.sha256(
            f"{customer_id}:{normalized_summary}".encode()
        ).hexdigest()

        smtp_accepted = False

        try:

            RUNTIME_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            lock = FileLock(
                str(HISTORY_FILE) + ".lock",
                timeout=30
            )

            with lock:

                history = {}

                if HISTORY_FILE.exists():

                    history = json.loads(
                        HISTORY_FILE.read_text(
                            encoding="utf-8"
                        )
                    )

                if not isinstance(history, dict):

                    raise ValueError(
                        "Invalid escalation history."
                    )

                # Prevent repeated escalation emails.
                if fingerprint in history:

                    return {
                        "success": True,
                        "sent": False,
                        "duplicate": True,
                        "message": (
                            "This issue has already "
                            "been escalated."
                        )
                    }

                # Construct the email.
                message = EmailMessage()

                message["From"] = sender

                message["To"] = recipient

                message["Subject"] = (
                    f"CommercePilot Support Escalation "
                    f"- {customer_id}"
                )

                message.set_content(
                    "COMMERCEPILOT AI - SUPPORT ESCALATION\n\n"
                    f"Customer ID: {customer_id}\n"
                    f"Time: {datetime.now(timezone.utc).isoformat()}\n\n"
                    f"Issue Summary:\n{safe_summary}\n\n"
                    "Please review and assist the customer.\n\n"
                    "Generated by CommercePilot AI."
                )

                # Secure Gmail SMTP connection.
                context = ssl.create_default_context()

                with smtplib.SMTP_SSL(
                    "smtp.gmail.com",
                    465,
                    context=context,
                    timeout=20
                ) as smtp:

                    smtp.login(
                        sender,
                        password
                    )

                    refused = smtp.send_message(
                        message
                    )

                    if refused:

                        raise RuntimeError(
                            "Recipient rejected."
                        )

                    smtp_accepted = True

                # Save duplicate-prevention history.
                history[fingerprint] = {
                    "customer_id": customer_id,
                    "sent_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }

                temp_file = HISTORY_FILE.with_suffix(
                    ".tmp"
                )

                temp_file.write_text(
                    json.dumps(history, indent=2),
                    encoding="utf-8"
                )

                os.replace(
                    temp_file,
                    HISTORY_FILE
                )

                return {
                    "success": True,
                    "sent": True,
                    "duplicate": False,
                    "message": (
                        "Issue escalated to the "
                        "support team successfully."
                    )
                }

        except Exception as exc:

            # Never print credentials or raw SMTP errors.
            print(
                "Gmail escalation error:",
                type(exc).__name__
            )

            if smtp_accepted:

                return {
                    "success": True,
                    "sent": True,
                    "duplicate_protection_saved": False,
                    "message": (
                        "Email accepted by Gmail, but "
                        "local tracking failed. "
                        "Do not retry automatically."
                    )
                }

            return {
                "success": False,
                "sent": False,
                "message": (
                    "Email submission could not be "
                    "confirmed. Check before retrying."
                )
            }


gmail_service = GmailService()
