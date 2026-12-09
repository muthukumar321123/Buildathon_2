
"""
CommercePilot AI - Interactive Hierarchical Crew Test.

Purpose:
- Test actual CrewAI hierarchical orchestration.
- Verify Managing Agent delegation.
- Verify Order Agent MCP tool execution.
- Verify Support Agent RAG tool execution.
- Test mixed-intent customer requests.

Gmail escalation is disabled for this CLI test.
Cart operations modify runtime Excel files only.
"""

import time

from agents.commerce_crew import CommerceCrew


# Fixed synthetic customer for testing.
CUSTOMER_ID = "CUST-001"


# Gmail submission is disabled during CLI testing.
ESCALATION_AUTHORIZED = False


EXIT_COMMANDS = {
    "exit",
    "quit",
    "q"
}


def print_banner():

    """
    Display application information.
    """

    print("\n" + "=" * 70)

    print("           COMMERCEPILOT AI")

    print("    HIERARCHICAL MULTI-AGENT TEST CONSOLE")

    print("=" * 70)

    print("Framework       : CrewAI")

    print("Process         : Hierarchical")

    print("Managing Agent  : Enabled")

    print("Specialists     : Order Agent, Support Agent")

    print("Order Tools     : Excel MCP Server")

    print("Support Tools   : FAQ RAG and Gmail")

    print("Active Customer :", CUSTOMER_ID)

    print("Gmail Authorized:", ESCALATION_AUTHORIZED)

    print("=" * 70)

    print("\nEnter a customer request.")

    print("Type 'help' for sample requests.")

    print("Type 'exit' or 'quit' to close the console.")

    print("\nIMPORTANT:")

    print("- Actual LLM API calls will be made.")

    print("- Cart changes affect runtime Excel files.")

    print("- Gmail escalation is disabled.")

    print("- Each request is processed independently.")

    print("=" * 70)


def print_help():

    """
    Display example customer requests.
    """

    print("\nAVAILABLE TEST SCENARIOS")

    print("-" * 70)

    examples = [

        "Show me 3 laptops available in the product catalogue.",

        "What is the warranty and compatibility of PROD-001?",

        "Add 1 unit of product PROD-001 to my cart.",

        "Add 2 more units of product PROD-001 to my cart.",

        "Show my current shopping cart.",

        "Track my order ORD-1201.",

        "Tell me the current price and warranty of PROD-001.",

        "Please escalate my unresolved smartphone issue to human support."
    ]

    for index, example in enumerate(
        examples,
        start=1
    ):

        print(f"{index}. {example}")

    print("-" * 70)

    print("Gmail escalation remains unauthorized.")

    print("Cart addition requests modify runtime data.")

    print("Type 'exit' to close the console.")


def main():

    """
    Start the interactive testing console.
    """

    print_banner()

    # Initialize the central orchestration module.
    try:

        commerce = CommerceCrew(
            verbose=True
        )

        customer_id = commerce.validate_customer(
            CUSTOMER_ID
        )

        print("\nSUCCESS: CommerceCrew initialized.")

        print("Validated Customer:", customer_id)

        print("Runtime Directory:", commerce.data_dir)

    except Exception as exc:

        print("\nINITIALIZATION FAILED")

        print("Error Type:", type(exc).__name__)

        print(
            "Check the runtime datasets and "
            "application configuration."
        )

        return


    request_count = 0

    completed_count = 0

    failed_count = 0


    # Continuous interactive customer requests.
    while True:

        try:

            message = input(
                "\nCustomer > "
            ).strip()

        except (KeyboardInterrupt, EOFError):

            print("\nClosing CommercePilot AI.")

            break


        # Exit without calling the LLM.
        if message.lower() in EXIT_COMMANDS:

            print("\nClosing CommercePilot AI.")

            break


        # Display help without calling the LLM.
        if message.lower() == "help":

            print_help()

            continue


        # Ignore empty requests.
        if not message:

            print(
                "Please enter a valid customer request."
            )

            continue


        request_count += 1

        print("\n" + "-" * 70)

        print("REQUEST NUMBER:", request_count)

        print("Customer ID:", customer_id)

        print("Starting hierarchical execution...")

        print("-" * 70)


        # Start execution duration measurement.
        start_time = time.perf_counter()


        try:

            # Actual hierarchical Crew execution.
            response = commerce.run(

                customer_id=customer_id,

                message=message,

                escalation_authorized=(
                    ESCALATION_AUTHORIZED
                )
            )


            elapsed_time = (
                time.perf_counter() - start_time
            )


            # Validate execution response.
            if not response.get("success"):

                raise RuntimeError(
                    "Crew execution was not successful."
                )


            if response.get("process") != "hierarchical":

                raise RuntimeError(
                    "Unexpected Crew process."
                )


            if response.get("customer_id") != customer_id:

                raise RuntimeError(
                    "Unexpected customer identity."
                )


            answer = response.get("answer")

            if not isinstance(answer, str) or not answer.strip():

                raise RuntimeError(
                    "Invalid Crew response."
                )


            completed_count += 1


            # Display final customer-facing response.
            print("\n" + "=" * 70)

            print("COMMERCEPILOT AI - FINAL RESPONSE")

            print("=" * 70)

            print(answer)

            print("\n" + "-" * 70)

            print("Execution Status : COMPLETED")

            print("Customer ID      :", customer_id)

            print("Process          :", response["process"])

            print(
                "Execution Time   :",
                f"{elapsed_time:.2f} seconds"
            )

            print("-" * 70)


        except KeyboardInterrupt:

            failed_count += 1

            print("\nExecution interrupted.")

            print(
                "If a cart operation was requested, "
                "verify the current cart before retrying."
            )

            break


        except Exception as exc:

            failed_count += 1

            elapsed_time = (
                time.perf_counter() - start_time
            )

            print("\n" + "=" * 70)

            print("COMMERCEPILOT AI - EXECUTION ERROR")

            print("=" * 70)

            print("Error Type:", type(exc).__name__)

            print(
                "Execution Time:",
                f"{elapsed_time:.2f} seconds"
            )

            print(
                "The request could not be completed "
                "successfully."
            )

            print(
                "Do not automatically retry cart "
                "mutations with uncertain outcomes."
            )

            print(
                "Check the current cart before "
                "repeating an interrupted request."
            )

            print("=" * 70)


    # Display final session statistics.
    print("\n" + "=" * 70)

    print("COMMERCEPILOT AI - SESSION SUMMARY")

    print("=" * 70)

    print("Total Requests      :", request_count)

    print("Completed Executions:", completed_count)

    print("Failed Executions   :", failed_count)

    print("Active Customer     :", customer_id)

    print("Gmail Authorized    :", ESCALATION_AUTHORIZED)

    print("=" * 70)

    print("Thank you for using CommercePilot AI.")


if __name__ == "__main__":

    main()
