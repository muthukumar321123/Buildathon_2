
"""
CommercePilot AI - Independent Order Agent Test.

Tests natural-language reasoning and actual MCP
tool selection using a standalone Crew.
"""

import os
import sys

from pathlib import Path

from crewai import Crew, Task, Process

from crewai_tools import MCPServerAdapter

from mcp import StdioServerParameters

from agents.order_agent import (
    create_order_agent,
    REQUIRED_ORDER_TOOLS
)

from services.runtime_service import (
    initialize_runtime_data
)


ROOT = Path(__file__).resolve().parent.parent


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - ORDER AGENT EXECUTION")
    print("=" * 60)

    data_dir = initialize_runtime_data()

    server_env = {
        **os.environ,
        "COMMERCEPILOT_DATA_DIR": str(data_dir),
        "COMMERCEPILOT_CUSTOMER_ID": "CUST-001"
    }

    for key in (
        "OPENAI_API_KEY",
        "GMAIL_SENDER",
        "GMAIL_APP_PASSWORD",
        "SUPPORT_TEAM_EMAIL"
    ):

        server_env.pop(key, None)

    server_params = StdioServerParameters(

        command=sys.executable,

        args=[
            "-m",
            "mcp_server.server"
        ],

        cwd=str(ROOT),

        env=server_env
    )

    # Discover only the nine business tools.
    with MCPServerAdapter(

        server_params,

        *sorted(REQUIRED_ORDER_TOOLS),

        connect_timeout=30

    ) as mcp_tools:

        order_agent = create_order_agent(

            mcp_tools=mcp_tools,

            verbose=True
        )

        customer_question = (
            "Track my order ORD-1201. "
            "Tell me the current status and "
            "tracking number."
        )

        print("\nCustomer:", customer_question)

        task = Task(

            description=(
                "Answer the following customer request "
                "using actual MCP tools.\n\n"

                f"Customer request: {customer_question}\n\n"

                "Use the track_order tool to retrieve "
                "verified shipment information. "
                "Do not invent any details."
            ),

            expected_output=(
                "The verified order ID, current order "
                "status, tracking number and expected "
                "delivery information if available."
            ),

            agent=order_agent
        )

        # Sequential is used only for this
        # independent single-agent test.
        crew = Crew(

            agents=[order_agent],

            tasks=[task],

            process=Process.sequential,

            verbose=True,

            memory=False,

            cache=False
        )

        result = crew.kickoff()

        answer = result.raw

        print("\n" + "=" * 60)

        print("ORDER AGENT FINAL RESPONSE")

        print("=" * 60)

        print(answer)

        # Validate known synthetic order details.
        assert "ORD-1201" in answer

        assert "SHIPPED" in answer.upper()

        assert "TRK-100201" in answer

        print("\nPASS: Expected order details verified")

    print("=" * 60)
    print("SUCCESS: ORDER AGENT EXECUTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
