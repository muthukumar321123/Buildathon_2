
"""
CommercePilot AI - Managing Agent Configuration Tests.

Validates:
- Agent initialization
- Manager role
- Specialist role consistency
- Delegation configuration
- Business tool isolation
- Intent classification instructions
- Security instructions

No LLM reasoning calls are required.
"""

from crewai import Agent

from agents.managing_agent import (
    create_managing_agent,
    MANAGER_ROLE,
    ORDER_AGENT_ROLE,
    SUPPORT_AGENT_ROLE
)

from agents.support_agent import (
    create_support_agent
)


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - MANAGING AGENT TESTS")
    print("=" * 60)

    manager = create_managing_agent(
        verbose=False
    )

    # TEST 1: Agent initialization.
    assert isinstance(manager, Agent)

    print("PASS 01: Managing Agent initialized")

    # TEST 2: Manager role.
    assert manager.role == MANAGER_ROLE

    assert manager.role == (
        "Ecommerce Managing Agent"
    )

    print("PASS 02: Managing Agent role verified")

    # TEST 3: Delegation enabled.
    assert manager.allow_delegation is True

    print("PASS 03: Manager delegation enabled")

    # TEST 4: No direct business tools.
    assert len(manager.tools) == 0

    print("PASS 04: Business tool isolation verified")

    # TEST 5: Specialist role names.
    assert ORDER_AGENT_ROLE == (
        "Ecommerce Order Management Specialist"
    )

    support_agent = create_support_agent(
        verbose=False
    )

    assert SUPPORT_AGENT_ROLE == support_agent.role

    assert ORDER_AGENT_ROLE in manager.backstory

    assert SUPPORT_AGENT_ROLE in manager.backstory

    print("PASS 05: Specialist role names verified")

    # TEST 6: Intent classification instructions.
    intent_categories = [

        "TRANSACTIONAL INTENT",

        "KNOWLEDGE INTENT",

        "ESCALATION INTENT",

        "MIXED INTENT",

        "GENERAL OR UNSUPPORTED INTENT"
    ]

    for intent in intent_categories:

        assert intent in manager.backstory, intent

    print("PASS 06: All five intent instructions present")

    # TEST 7: Delegation instructions.
    assert (
        "DELEGATION RULES"
        in manager.backstory
    )

    assert (
        "Use CrewAI delegation tools"
        in manager.backstory
    )

    print("PASS 07: Delegation instructions verified")

    # TEST 8: Security instructions.
    assert (
        "SECURITY AND SAFETY RULES"
        in manager.backstory
    )

    assert (
        "Never bypass Gmail escalation authorization"
        in manager.backstory
    )

    assert (
        "Never change or override the active customer ID"
        in manager.backstory
    )

    print("PASS 08: Security instructions verified")

    # TEST 9: Execution configuration.
    assert manager.max_iter == 10

    assert manager.cache is False

    assert manager.allow_code_execution is False

    print("PASS 09: Execution configuration verified")

    # TEST 10: Final response instructions.
    assert (
        "FINAL RESPONSE RULES"
        in manager.backstory
    )

    assert (
        "Preserve relevant knowledge-base citations"
        in manager.backstory
    )

    print("PASS 10: Final response instructions verified")

    print("\nManager Configuration:")

    print("Role:", manager.role)

    print("Delegation:", manager.allow_delegation)

    print("Business Tools:", len(manager.tools))

    print("Max Iterations:", manager.max_iter)

    print("Intent Categories:", len(intent_categories))

    print("=" * 60)

    print("SUCCESS: ALL 10 MANAGING AGENT TESTS PASSED")

    print("Configuration verified successfully.")

    print("No LLM reasoning calls performed.")

    print("=" * 60)


if __name__ == "__main__":
    main()
