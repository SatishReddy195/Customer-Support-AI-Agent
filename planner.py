import os

from google import genai

from retriever import (
    load_sops,
    build_bm25_index,
    SOPRetriever,
)


# ============================================================
# Gemini configuration
# ============================================================

MODEL_NAME = "gemini-3.5-flash-lite"


# ============================================================
# Planning Agent
# ============================================================

class PlanningAgent:

    def __init__(self, retriever):

        self.retriever = retriever

        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

        self.client = genai.Client(
            api_key=api_key
        )

    # --------------------------------------------------------
    # Generate action plan
    # --------------------------------------------------------

    def generate_plan(
        self,
        message,
        department
    ):

        # Retrieve relevant SOPs
        retrieved_sops = (
            self.retriever.retrieve(
                message,
                department
            )
        )

        # ----------------------------------------------------
        # Build SOP context
        # ----------------------------------------------------

        sop_context_parts = []

        for sop in retrieved_sops:

            sop_context_parts.append(
                f"""
SOP ID: {sop['sop_id']}
Relevance Score: {sop['score']:.4f}

{sop['excerpt']}
"""
            )

        sop_context = "\n".join(
            sop_context_parts
        )

        # ----------------------------------------------------
        # Planning prompt
        # ----------------------------------------------------

        prompt = f"""
You are an expert customer support planning agent.

Your job is to create a clear, actionable plan
for handling the customer's request.

CUSTOMER MESSAGE:
{message}

DEPARTMENT:
{department}

RELEVANT PROCEDURES (SOPs):
{sop_context}

Create a specific, numbered action plan.

The plan should include:

1. Specific steps the support agent should take
2. Relevant SOP references
3. Verification or security requirements
4. Escalation criteria
5. Expected timeline
6. Important edge cases or system limitations

Base the plan on the supplied SOP information.

Do not invent company policies that are not supported
by the supplied SOPs.

Return ONLY the numbered action plan.
"""

        # ----------------------------------------------------
        # Gemini
        # ----------------------------------------------------

        response = (
            self.client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
        )

        return {
            "message": message,
            "department": department,
            "retrieved_sops": retrieved_sops,
            "plan": response.text,
        }


# ============================================================
# Standalone test
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER SUPPORT PLANNING AGENT")
    print("=" * 70)

    # --------------------------------------------------------
    # Load SOPs
    # --------------------------------------------------------

    print("\nLoading SOPs...")

    sops_db = load_sops()

    print(
        f"Loaded {len(sops_db)} SOP files."
    )

    # --------------------------------------------------------
    # Build BM25
    # --------------------------------------------------------

    print("\nBuilding BM25 index...")

    bm25_index, sop_ids = (
        build_bm25_index(
            sops_db
        )
    )

    print(
        f"BM25 index built over "
        f"{len(sop_ids)} documents."
    )

    # --------------------------------------------------------
    # Create retriever
    # --------------------------------------------------------

    retriever = SOPRetriever(
        sops_db=sops_db,
        bm25_index=bm25_index,
        sop_ids=sop_ids,
        top_k=4,
    )

    # --------------------------------------------------------
    # Create planning agent
    # --------------------------------------------------------

    planner = PlanningAgent(
        retriever
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    message = (
        "I was charged twice for my order!"
    )

    department = "BILLING"

    print("\n" + "=" * 70)

    print(
        f"Customer: {message}"
    )

    print(
        f"Department: {department}"
    )

    print("=" * 70)

    result = planner.generate_plan(
        message,
        department
    )

    # --------------------------------------------------------
    # Display retrieved SOPs
    # --------------------------------------------------------

    print("\nRETRIEVED SOPs")
    print("-" * 70)

    for rank, sop in enumerate(
        result["retrieved_sops"],
        1
    ):

        print(
            f"{rank}. {sop['sop_id']} "
            f"(score={sop['score']:.4f})"
        )

    # --------------------------------------------------------
    # Display plan
    # --------------------------------------------------------

    print("\nACTION PLAN")
    print("-" * 70)

    print(
        result["plan"]
    )

    print("\n" + "=" * 70)
    print("PLANNING TEST COMPLETE")
    print("=" * 70)