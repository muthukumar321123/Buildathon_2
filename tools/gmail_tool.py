
"""
CommercePilot AI - CrewAI Gmail Escalation Tool.

Connects the Support Agent to the existing
Gmail Escalation Service.
"""

import json

from typing import Type

from crewai.tools import BaseTool

from pydantic import BaseModel, Field, PrivateAttr

from services.gmail_service import gmail_service


class GmailToolInput(BaseModel):

    """Input schema for the Gmail escalation tool."""

    issue_summary: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description=(
            "Concise summary of the unresolved "
            "customer issue. Do not include passwords, "
            "OTPs, payment details or API keys."
        )
    )


class GmailEscalationTool(BaseTool):

    name: str = "escalate_to_support_team"

    description: str = (
        "Send an escalation email to the authorized "
        "CommercePilot human support team. "
        "Use only when the customer explicitly "
        "requests or agrees to escalation. "
        "Do not use for ordinary FAQ questions. "
        "Provide a concise summary of the issue. "
        "Never include sensitive credentials. "
        "Never claim an email was sent unless "
        "the tool confirms sent=true. "
        "If duplicate=true, explain that the issue "
        "has already been escalated."
    )

    args_schema: Type[BaseModel] = GmailToolInput

    # Application-controlled values.
    _customer_id: str = PrivateAttr()

    _authorized: bool = PrivateAttr()

    def __init__(
        self,
        customer_id: str,
        authorized: bool = False,
        **kwargs
    ):

        super().__init__(**kwargs)

        self._customer_id = customer_id

        self._authorized = authorized

    def _run(
        self,
        issue_summary: str
    ) -> str:

        """Execute the Gmail escalation service."""

        if not self._authorized:

            return json.dumps({
                "success": False,
                "sent": False,
                "message": (
                    "Customer escalation consent "
                    "has not been confirmed."
                )
            })

        try:

            result = gmail_service.send_escalation(
                customer_id=self._customer_id,
                issue_summary=issue_summary
            )

            return json.dumps(
                result,
                ensure_ascii=False
            )

        except Exception as exc:

            print(
                "Gmail tool error:",
                type(exc).__name__
            )

            return json.dumps({
                "success": False,
                "sent": False,
                "message": (
                    "Email submission could not be "
                    "confirmed. Do not retry automatically."
                )
            })
