
"""
CommercePilot AI - Hierarchical Crew Module Tests.

Validates:
- Customer and message inputs
- Escalation authorization
- MCP subprocess configuration
- Customer Task configuration
- Hierarchical Crew construction
- MCP connection lifecycle
- Response and failure handling

External execution components are mocked.
No actual LLM calls or Gmail submissions.
"""

import sys
import unittest

from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from crewai import Process

from agents.commerce_crew import CommerceCrew

from agents.order_agent import REQUIRED_ORDER_TOOLS

from agents.managing_agent import (
    ORDER_AGENT_ROLE,
    SUPPORT_AGENT_ROLE
)


MODULE = "agents.commerce_crew"


class TestCommerceCrew(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.commerce = CommerceCrew(
            verbose=False
        )


    # ==========================================
    # CUSTOMER VALIDATION
    # ==========================================

    def test_01_valid_customer(self):

        result = self.commerce.validate_customer(
            "CUST-001"
        )

        self.assertEqual(result, "CUST-001")


    def test_02_customer_normalization(self):

        result = self.commerce.validate_customer(
            "  cust-025  "
        )

        self.assertEqual(result, "CUST-025")


    def test_03_invalid_customer_format(self):

        with self.assertRaises(ValueError):

            self.commerce.validate_customer(
                "ADMIN"
            )


    def test_04_nonexistent_customer(self):

        with self.assertRaises(ValueError):

            self.commerce.validate_customer(
                "CUST-999"
            )


    def test_05_invalid_customer_type(self):

        with self.assertRaises(ValueError):

            self.commerce.validate_customer(
                123
            )


    # ==========================================
    # MESSAGE VALIDATION
    # ==========================================

    def test_06_valid_message(self):

        message = "Track my order ORD-1201."

        result = self.commerce.validate_message(
            message
        )

        self.assertEqual(result, message)


    def test_07_message_normalization(self):

        result = self.commerce.validate_message(
            "  Show my cart.  "
        )

        self.assertEqual(
            result,
            "Show my cart."
        )


    def test_08_empty_message(self):

        for message in ("", "   "):

            with self.subTest(message=message):

                with self.assertRaises(ValueError):

                    self.commerce.validate_message(
                        message
                    )


    def test_09_message_length_limit(self):

        valid_message = "A" * 4000

        self.assertEqual(
            len(
                self.commerce.validate_message(
                    valid_message
                )
            ),
            4000
        )

        with self.assertRaises(ValueError):

            self.commerce.validate_message(
                "A" * 4001
            )


    def test_10_invalid_message_type(self):

        for message in (None, 123, [], {}):

            with self.subTest(message=message):

                with self.assertRaises(ValueError):

                    self.commerce.validate_message(
                        message
                    )


    # ==========================================
    # AUTHORIZATION VALIDATION
    # ==========================================

    def test_11_invalid_authorization_type(self):

        with patch(
            f"{MODULE}.MCPServerAdapter"
        ) as adapter:

            for value in (
                "true",
                "false",
                1,
                0,
                None
            ):

                with self.subTest(value=value):

                    with self.assertRaises(ValueError):

                        self.commerce.run(

                            customer_id="CUST-001",

                            message="Escalate my issue.",

                            escalation_authorized=value
                        )

            adapter.assert_not_called()


    def test_12_invalid_requests_blocked_before_mcp(self):

        with patch(
            f"{MODULE}.MCPServerAdapter"
        ) as adapter:

            with self.assertRaises(ValueError):

                self.commerce.run(

                    customer_id="CUST-999",

                    message="Show my cart."
                )

            with self.assertRaises(ValueError):

                self.commerce.run(

                    customer_id="CUST-001",

                    message="   "
                )

            adapter.assert_not_called()


    # ==========================================
    # MCP CONFIGURATION
    # ==========================================

    def test_13_mcp_python_interpreter(self):

        params = self.commerce.create_mcp_parameters(
            "CUST-001"
        )

        self.assertEqual(
            params.command,
            sys.executable
        )

        self.assertEqual(
            params.args,
            ["-m", "mcp_server.server"]
        )


    def test_14_mcp_customer_scope(self):

        first = self.commerce.create_mcp_parameters(
            "CUST-001"
        )

        second = self.commerce.create_mcp_parameters(
            "CUST-002"
        )

        self.assertEqual(
            first.env["COMMERCEPILOT_CUSTOMER_ID"],
            "CUST-001"
        )

        self.assertEqual(
            second.env["COMMERCEPILOT_CUSTOMER_ID"],
            "CUST-002"
        )


    def test_15_mcp_runtime_directory(self):

        params = self.commerce.create_mcp_parameters(
            "CUST-001"
        )

        self.assertEqual(

            params.env["COMMERCEPILOT_DATA_DIR"],

            str(self.commerce.data_dir)
        )

        self.assertTrue(
            self.commerce.data_dir.is_dir()
        )


    def test_16_mcp_credentials_excluded(self):

        test_credentials = {

            "OPENAI_API_KEY": "mock-openai-key",

            "GMAIL_SENDER": "mock@example.com",

            "GMAIL_APP_PASSWORD": "mock-password",

            "SUPPORT_TEAM_EMAIL": "support@example.com"
        }

        with patch.dict(
            "os.environ",
            test_credentials
        ):

            params = (
                self.commerce.create_mcp_parameters(
                    "CUST-001"
                )
            )

            for key in test_credentials:

                self.assertNotIn(
                    key,
                    params.env
                )


    # ==========================================
    # TASK CONFIGURATION
    # ==========================================

    def test_17_hierarchical_task_configuration(self):

        task = self.commerce.create_customer_task(

            "CUST-001",

            "Track my order ORD-1201.",

            False
        )

        self.assertIsNone(task.agent)

        self.assertTrue(task.expected_output)

        self.assertIn(
            ORDER_AGENT_ROLE,
            task.description
        )

        self.assertIn(
            SUPPORT_AGENT_ROLE,
            task.description
        )

        self.assertIn(
            "ORD-1201",
            task.description
        )


    def test_18_task_authorization_context(self):

        for authorized in (False, True):

            with self.subTest(authorized=authorized):

                task = self.commerce.create_customer_task(

                    "CUST-001",

                    "Escalate my issue.",

                    authorized
                )

                expected = (
                    '"escalation_authorized": true'
                    if authorized
                    else
                    '"escalation_authorized": false'
                )

                self.assertIn(
                    expected,
                    task.description
                )


    # ==========================================
    # MOCK EXECUTION HELPER
    # ==========================================

    def mock_execution(
        self,
        answer="Verified test response.",
        missing_tool=None
    ):

        stack = ExitStack()

        self.addCleanup(stack.close)

        mocks = SimpleNamespace()

        mocks.adapter = stack.enter_context(

            patch(
                f"{MODULE}.MCPServerAdapter"
            )
        )

        mocks.order_factory = stack.enter_context(

            patch(
                f"{MODULE}.create_order_agent"
            )
        )

        mocks.support_factory = stack.enter_context(

            patch(
                f"{MODULE}.create_support_agent"
            )
        )

        mocks.manager_factory = stack.enter_context(

            patch(
                f"{MODULE}.create_managing_agent"
            )
        )

        mocks.gmail_factory = stack.enter_context(

            patch(
                f"{MODULE}.GmailEscalationTool"
            )
        )

        mocks.crew_factory = stack.enter_context(

            patch(
                f"{MODULE}.Crew"
            )
        )

        mocks.tools = [

            SimpleNamespace(name=name)

            for name in sorted(
                REQUIRED_ORDER_TOOLS
            )

            if name != missing_tool
        ]

        mocks.context = mocks.adapter.return_value

        mocks.active = False

        def enter_context():

            mocks.active = True

            return mocks.tools

        def exit_context(*args):

            mocks.active = False

            return False

        mocks.context.__enter__.side_effect = (
            enter_context
        )

        mocks.context.__exit__.side_effect = (
            exit_context
        )

        mocks.order = (
            mocks.order_factory.return_value
        )

        mocks.support = (
            mocks.support_factory.return_value
        )

        mocks.manager = (
            mocks.manager_factory.return_value
        )

        mocks.gmail = (
            mocks.gmail_factory.return_value
        )

        mocks.crew = (
            mocks.crew_factory.return_value
        )

        def kickoff():

            # Verify MCP is still connected
            # during actual orchestration call.
            self.assertTrue(mocks.active)

            return SimpleNamespace(
                raw=answer
            )

        mocks.crew.kickoff.side_effect = kickoff

        return mocks


    # ==========================================
    # HIERARCHICAL ORCHESTRATION
    # ==========================================

    def test_19_native_hierarchical_configuration(self):

        mocks = self.mock_execution()

        self.commerce.run(

            customer_id="CUST-001",

            message="Show my cart."
        )

        config = (
            mocks.crew_factory.call_args.kwargs
        )

        self.assertEqual(

            config["process"],

            Process.hierarchical
        )

        self.assertIs(

            config["manager_agent"],

            mocks.manager
        )

        self.assertEqual(

            config["agents"],

            [mocks.order, mocks.support]
        )

        self.assertNotIn(

            mocks.manager,

            config["agents"]
        )

        self.assertEqual(
            len(config["tasks"]),
            1
        )

        self.assertIsNone(
            config["tasks"][0].agent
        )

        self.assertFalse(config["memory"])

        self.assertFalse(config["cache"])

        mocks.crew.kickoff.assert_called_once_with()


    def test_20_mcp_tools_attached_to_order_agent(self):

        mocks = self.mock_execution()

        self.commerce.run(

            customer_id="CUST-001",

            message="Show me laptops."
        )

        attached_tools = (

            mocks.order_factory.call_args.kwargs[
                "mcp_tools"
            ]
        )

        names = {

            tool.name

            for tool in attached_tools
        }

        self.assertEqual(
            names,
            REQUIRED_ORDER_TOOLS
        )

        self.assertEqual(
            len(attached_tools),
            10
        )

        adapter_args = (
            mocks.adapter.call_args.args
        )

        self.assertEqual(

            set(adapter_args[1:]),

            REQUIRED_ORDER_TOOLS
        )


    def test_21_gmail_default_authorization_blocked(self):

        mocks = self.mock_execution()

        self.commerce.run(

            customer_id="CUST-001",

            message="Escalate my issue."
        )

        mocks.gmail_factory.assert_called_once_with(

            customer_id="CUST-001",

            authorized=False
        )

        mocks.support_factory.assert_called_once_with(

            additional_tools=[mocks.gmail],

            verbose=False
        )


    def test_22_gmail_explicit_authorization_forwarded(self):

        mocks = self.mock_execution()

        self.commerce.run(

            customer_id="CUST-002",

            message="Please escalate my issue.",

            escalation_authorized=True
        )

        mocks.gmail_factory.assert_called_once_with(

            customer_id="CUST-002",

            authorized=True
        )

        mocks.support_factory.assert_called_once_with(

            additional_tools=[mocks.gmail],

            verbose=False
        )


    # ==========================================
    # RESPONSE AND FAILURE HANDLING
    # ==========================================

    def test_23_standardized_execution_response(self):

        mocks = self.mock_execution(

            answer="Verified order response."
        )

        result = self.commerce.run(

            customer_id="cust-001",

            message="Track my order."
        )

        self.assertEqual(

            result,

            {
                "success": True,

                "customer_id": "CUST-001",

                "answer": "Verified order response.",

                "process": "hierarchical"
            }
        )

        mocks.context.__enter__.assert_called_once()

        mocks.context.__exit__.assert_called_once()

        self.assertFalse(mocks.active)


    def test_24_empty_response_rejected(self):

        mocks = self.mock_execution(
            answer="   "
        )

        with self.assertRaises(RuntimeError):

            self.commerce.run(

                customer_id="CUST-001",

                message="Show my cart."
            )

        mocks.context.__exit__.assert_called_once()

        self.assertFalse(mocks.active)


    def test_25_missing_mcp_tool_rejected(self):

        mocks = self.mock_execution(

            missing_tool="track_order"
        )

        with self.assertRaisesRegex(

            RuntimeError,

            "track_order"
        ):

            self.commerce.run(

                customer_id="CUST-001",

                message="Track my order."
            )

        mocks.crew_factory.assert_not_called()

        mocks.context.__exit__.assert_called_once()

        self.assertFalse(mocks.active)


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
