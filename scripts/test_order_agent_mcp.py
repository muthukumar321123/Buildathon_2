
"""
CommercePilot AI - Order Agent MCP Integration Test.

Tests:
1. Runtime data initialization.
2. Actual MCP subprocess connection.
3. MCP tool discovery.
4. MCP health check.
5. Actual product catalogue tool execution.
6. Actual cart retrieval.
7. Order Agent creation.
8. Required tool attachment.
9. Customer identity parameter isolation.
10. Specialist delegation configuration.

No LLM reasoning call is required.
No Excel cart mutations are performed.
"""

import os
import sys
import json

from pathlib import Path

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


def parse_tool_result(raw):

    """
    Normalize common MCP adapter response formats.
    """

    if isinstance(raw, str):

        return parse_tool_result(
            json.loads(raw)
        )

    if isinstance(raw, list):

        if len(raw) == 1:

            return parse_tool_result(raw[0])

        raise ValueError(
            "Unexpected MCP response list."
        )

    if isinstance(raw, dict):

        if "success" in raw or "status" in raw:

            return raw

        for key in (
            "structuredContent",
            "structured_content",
            "content",
            "text"
        ):

            if key in raw and raw[key] is not None:

                return parse_tool_result(raw[key])

        return raw

    if hasattr(raw, "model_dump"):

        return parse_tool_result(
            raw.model_dump()
        )

    raise ValueError(
        f"Unsupported MCP result: {type(raw).__name__}"
    )


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - ORDER AGENT MCP TEST")
    print("=" * 60)

    customer_id = "CUST-001"

    # TEST 1: Initialize runtime data.
    data_dir = initialize_runtime_data()

    assert data_dir.is_dir()

    print("PASS 01: Runtime data initialized")

    print("Runtime Directory:", data_dir)
    print("Active Customer:", customer_id)

    # Configure the actual MCP subprocess.
    server_env = {
        **os.environ,
        "COMMERCEPILOT_DATA_DIR": str(data_dir),
        "COMMERCEPILOT_CUSTOMER_ID": customer_id
    }

    # MCP Excel operations do not require
    # OpenAI or Gmail credentials.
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

    print("\nConnecting to actual Excel MCP Server...")

    # TEST 2: Establish actual MCP connection.
    with MCPServerAdapter(
        server_params,
        connect_timeout=30
    ) as available_tools:

        print("PASS 02: MCP connection established")

        # TEST 3: Discover MCP tools.
        tools = {
            tool.name: tool
            for tool in available_tools
        }

        expected_tools = (
            REQUIRED_ORDER_TOOLS | {"health_check"}
        )

        assert set(tools) == expected_tools, (
            f"Unexpected discovered tools: {set(tools)}"
        )

        print("\nDiscovered MCP Tools:")

        for index, name in enumerate(
            sorted(tools),
            start=1
        ):

            print(f"{index:02d}. {name}")

        print("\nPASS 03: All 10 MCP tools discovered")

        # TEST 4: Execute actual health check.
        health = parse_tool_result(
            tools["health_check"].run()
        )

        assert health.get("status") == "healthy", health

        print("PASS 04: MCP health check successful")

        # TEST 5: Execute actual product search.
        products = parse_tool_result(

            tools["search_products"].run(

                query="",

                category="Laptops",

                limit=3
            )
        )

        assert products["success"], products

        assert len(products["products"]) == 3

        print("\nProduct Search Result:")

        for product in products["products"]:

            print(
                product["product_id"],
                "|",
                product["name"],
                "| INR",
                product["price"]
            )

        print("PASS 05: Actual MCP product search successful")

        # TEST 6: Read the active customer's cart.
        cart = parse_tool_result(
            tools["get_cart"].run()
        )

        assert cart["success"], cart

        assert cart["customer_id"] == customer_id

        print("\nCurrent Cart:")

        print(
            json.dumps(
                cart,
                indent=2,
                ensure_ascii=False
            )
        )

        print("PASS 06: Customer cart retrieved through MCP")

        # TEST 7: Create Order Agent.
        order_agent = create_order_agent(

            mcp_tools=available_tools,

            verbose=False
        )

        assert order_agent.role == (
            "Ecommerce Order Management Specialist"
        )

        print("PASS 07: Order Agent created successfully")

        # TEST 8: Verify approved tools.
        agent_tool_names = {
            tool.name
            for tool in order_agent.tools
        }

        assert len(order_agent.tools) == 9

        assert agent_tool_names == REQUIRED_ORDER_TOOLS

        assert "health_check" not in agent_tool_names

        print("PASS 08: All 9 business tools attached")

        # TEST 9: Verify customer ID is not
        # exposed as an agent-controlled tool argument.
        for tool in order_agent.tools:

            schema = tool.args_schema

            if schema is not None:

                assert "customer_id" not in (
                    schema.model_fields
                ), tool.name

        print("PASS 09: Customer identity parameter isolated")

        # TEST 10: Specialist delegation disabled.
        assert not order_agent.allow_delegation

        print("PASS 10: Specialist delegation disabled")

        print("\nAgent Role:", order_agent.role)

        print("Attached Tools:", len(order_agent.tools))

    # MCP connection is closed automatically.
    print("\nMCP connection closed successfully.")

    print("=" * 60)
    print("SUCCESS: ALL 10 ORDER AGENT MCP TESTS PASSED")
    print("Actual MCP connection verified.")
    print("No LLM reasoning calls required.")
    print("No cart mutations performed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
