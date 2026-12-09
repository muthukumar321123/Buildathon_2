
"""
CommercePilot AI - Standalone Support Agent Test.

This sequential crew is only a test harness.
The final multi-agent architecture will use
CrewAI Process.hierarchical.
"""

from crewai import Crew, Task, Process

from agents.support_agent import create_support_agent

from tools.rag_tool import get_retrieval_service


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - SUPPORT AGENT TEST")
    print("=" * 60)

    support_agent = create_support_agent(
        verbose=True
    )

    assert len(support_agent.tools) == 1

    assert (
        support_agent.tools[0].name
        == "search_support_knowledge"
    )

    print("PASS: Support Agent initialized")

    print("PASS: FAQ RAG tool attached")

    question = input(
        "\nEnter customer support question: "
    ).strip()

    if not question:

        raise ValueError(
            "Customer question is required."
        )

    support_task = Task(

        description=(
            "Respond to the following customer "
            "support question.\n\n"

            f"Customer question:\n{question}\n\n"

            "Use the search_support_knowledge "
            "tool to retrieve relevant evidence.\n"

            "If the question contains a product ID, "
            "use the correct product filter.\n"

            "For factual answers, include the "
            "original knowledge base source path.\n"

            "Do not invent missing information.\n"

            "Do not claim to have performed an "
            "order operation or sent an email."
        ),

        expected_output=(
            "A concise customer-friendly answer "
            "based on retrieved knowledge, followed "
            "by a Sources section containing the "
            "original Markdown source paths. "
            "If the information cannot be verified, "
            "clearly state that limitation."
        ),

        agent=support_agent
    )

    crew = Crew(

        agents=[
            support_agent
        ],

        tasks=[
            support_task
        ],

        process=Process.sequential,

        verbose=True,

        memory=False,

        cache=False
    )

    retrieval_service = get_retrieval_service()

    before = retrieval_service.get_statistics()

    result = crew.kickoff()

    after = retrieval_service.get_statistics()

    answer = result.raw

    print("\n" + "=" * 60)

    print("FINAL CUSTOMER RESPONSE")

    print("=" * 60)

    print(answer)

    print("\nRETRIEVAL STATISTICS")

    for key, value in after.items():

        print(f"{key}: {value}")

    api_delta = (
        after["query_embedding_api_requests"]
        - before["query_embedding_api_requests"]
    )

    cache_delta = (
        after["cache_hits"]
        - before["cache_hits"]
    )

    assert answer.strip(), (
        "Agent returned an empty answer."
    )

    assert api_delta + cache_delta > 0, (
        "No successful knowledge retrieval "
        "activity was detected."
    )

    print("\nPASS: Agent returned a response")

    print("PASS: Retrieval activity verified")

    print(
        "New query embedding requests:",
        api_delta
    )

    print(
        "Query cache hits:",
        cache_delta
    )

    print("=" * 60)

    print("SUCCESS: SUPPORT AGENT EXECUTION COMPLETED")

    print("=" * 60)


if __name__ == "__main__":

    main()
