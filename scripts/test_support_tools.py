
"""
CommercePilot AI - Support Agent Tool Integration.
"""

from agents.support_agent import create_support_agent
from tools.gmail_tool import GmailEscalationTool


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - SUPPORT AGENT INTEGRATION")
    print("=" * 60)

    gmail_tool = GmailEscalationTool(
        customer_id="CUST-001",
        authorized=False
    )

    support_agent = create_support_agent(
        additional_tools=[gmail_tool],
        verbose=False
    )

    tool_names = [
        tool.name
        for tool in support_agent.tools
    ]

    assert len(tool_names) == 2

    assert set(tool_names) == {
        "search_support_knowledge",
        "escalate_to_support_team"
    }

    print("Agent:", support_agent.role)

    print("\nAvailable Tools:")

    for index, name in enumerate(
        tool_names, start=1
    ):
        print(f"{index}. {name}")

    assert not support_agent.allow_delegation

    print("\nPASS: FAQ RAG Tool attached")
    print("PASS: Gmail Escalation Tool attached")
    print("PASS: Agent delegation disabled")

    print("=" * 60)
    print("SUCCESS: SUPPORT AGENT INTEGRATION VERIFIED")
    print("=" * 60)


if __name__ == "__main__":
    main()
