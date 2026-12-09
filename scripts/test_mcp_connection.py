
"""
CommercePilot AI - MCP Client Connection Test.

Tests MCP initialization, tool discovery
and remote tool execution.
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parent.parent


async def main():

    print("=" * 50)
    print("COMMERCEPILOT AI - MCP CONNECTION TEST")
    print("=" * 50)

    # Configure MCP Server process
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(ROOT)
    )

    print("\n[1] Starting MCP Server...")

    # Establish stdio communication
    async with stdio_client(server_params) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            # Initialize MCP session
            print("[2] Initializing MCP session...")

            await session.initialize()

            print("PASS: MCP session initialized")

            # Discover available tools
            print("\n[3] Discovering MCP tools...")

            tools_response = await session.list_tools()

            tool_names = [
                tool.name
                for tool in tools_response.tools
            ]

            for tool in tools_response.tools:
                print(f"Tool: {tool.name}")
                print(f"Description: {tool.description}")

            assert "health_check" in tool_names, (
                "health_check tool not found"
            )

            print("PASS: health_check tool discovered")

            # Execute MCP tool
            print("\n[4] Executing health_check tool...")

            result = await session.call_tool(
                "health_check",
                arguments={}
            )

            assert not result.isError, (
                "MCP tool execution failed"
            )

            # Extract response
            payload = getattr(
                result,
                "structuredContent",
                None
            )

            if not isinstance(payload, dict) or (
                "status" not in payload
            ):
                payload = None

                for content in result.content:
                    if content.type == "text":
                        try:
                            data = json.loads(content.text)

                            if isinstance(data, dict):
                                payload = data
                                break

                        except json.JSONDecodeError:
                            continue

            assert isinstance(payload, dict), (
                "Invalid MCP response"
            )

            print("\nMCP Server Response:")

            print(json.dumps(payload, indent=4))

            assert payload.get("status") == "healthy", (
                "Unexpected server health status"
            )

            print("\nPASS: MCP tool executed successfully")

    print("\nPASS: MCP session closed successfully")

    print("=" * 50)
    print("SUCCESS: ALL MCP CONNECTION TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
