from router import RouterAgent
from retriever import (
    load_sops,
    build_bm25_index,
    SOPRetriever,
)
from planner import PlanningAgent


class CustomerSupportAgent:

    def __init__(self):

        print("Initializing Customer Support Agent...")

        # ----------------------------------------------------
        # 1. Router
        # ----------------------------------------------------

        self.router = RouterAgent()

        # ----------------------------------------------------
        # 2. Load SOPs
        # ----------------------------------------------------

        self.sops_db = load_sops()

        print(
            f"Loaded {len(self.sops_db)} SOP files."
        )

        # ----------------------------------------------------
        # 3. Build BM25 index
        # ----------------------------------------------------

        self.bm25_index, self.sop_ids = (
            build_bm25_index(
                self.sops_db
            )
        )

        print(
            f"BM25 index built over "
            f"{len(self.sop_ids)} SOPs."
        )

        # ----------------------------------------------------
        # 4. Create retriever
        # ----------------------------------------------------

        self.retriever = SOPRetriever(
            sops_db=self.sops_db,
            bm25_index=self.bm25_index,
            sop_ids=self.sop_ids,
            top_k=4,
        )

        # ----------------------------------------------------
        # 5. Create planner
        # ----------------------------------------------------

        self.planner = PlanningAgent(
            self.retriever
        )

        print(
            "Customer Support Agent ready!"
        )

    # ========================================================
    # Customer response generation
    # ========================================================

    def generate_customer_response(
        self,
        message,
        department,
        reasoning,
        plan,
        conversation_history=None,
    ):
        """
        Generate a customer-facing response using Gemini.

        The conversation history is supplied so Gemini can
        understand follow-up messages such as:

            Customer: I was charged twice.
            Agent: Please provide your order number.
            Customer: ORD-12345

        The internal router/retriever/planner remain unchanged.
        """

        if conversation_history is None:
            conversation_history = []

        # ----------------------------------------------------
        # Convert conversation history into readable text
        # ----------------------------------------------------

        history_text = ""

        if conversation_history:

            history_lines = []

            for item in conversation_history:

                role = item.get(
                    "role",
                    ""
                )

                content = item.get(
                    "content",
                    ""
                )

                if role == "customer":
                    label = "Customer"

                elif role == "assistant":
                    label = "Support Agent"

                else:
                    label = role.capitalize()

                history_lines.append(
                    f"{label}: {content}"
                )

            history_text = "\n".join(
                history_lines
            )

        else:

            history_text = (
                "No previous conversation."
            )

        # ----------------------------------------------------
        # Import Gemini SDK
        # ----------------------------------------------------

        from google import genai

        import os

        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:

            raise ValueError(
                "GEMINI_API_KEY is not configured."
            )

        client = genai.Client(
            api_key=api_key
        )

        # ----------------------------------------------------
        # Gemini prompt
        # ----------------------------------------------------

        prompt = f"""
You are a professional customer support AI agent.

Your job is to respond directly to the customer.

IMPORTANT RULES:

1. Use the conversation history to understand
   follow-up messages.

2. Do not treat a short follow-up message as a
   completely new customer issue.

3. Be polite, professional, concise, and helpful.

4. Do not expose internal system information.

5. Do not mention BM25.

6. Do not mention internal routing.

7. Do not mention internal reasoning.

8. Do not expose the SOP text to the customer.

9. Do not claim that you actually accessed a billing,
   order, payment, warehouse, or other internal system
   unless such an action was actually performed.

10. If information is missing, ask the customer for
    the information required to continue.

11. Use the recommended action plan as guidance,
    but communicate naturally.

12. Never invent order details, payment details,
    refund confirmations, tracking information,
    account information, or other facts.

------------------------------------------------------------
PREVIOUS CONVERSATION
------------------------------------------------------------

{history_text}

------------------------------------------------------------
CURRENT CUSTOMER MESSAGE
------------------------------------------------------------

{message}

------------------------------------------------------------
INTERNAL DEPARTMENT
------------------------------------------------------------

{department}

------------------------------------------------------------
INTERNAL ROUTING REASON
------------------------------------------------------------

{reasoning}

------------------------------------------------------------
INTERNAL ACTION PLAN
------------------------------------------------------------

{plan}

------------------------------------------------------------
TASK
------------------------------------------------------------

Generate the best customer-facing response to the
CURRENT CUSTOMER MESSAGE.

If the customer is providing information requested
earlier, acknowledge that information and continue
the conversation naturally.

Return ONLY the customer-facing response.
"""

        # ----------------------------------------------------
        # Generate response
        # ----------------------------------------------------

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )

        return response.text.strip()

    # ========================================================
    # Process customer request
    # ========================================================

    def handle_customer_message(
        self,
        message,
        conversation_history=None,
    ):
        """
        Complete customer-support workflow.

        Flow:

        Customer message
              ↓
           Router
              ↓
          Department
              ↓
          Retriever
              ↓
             SOPs
              ↓
           Planner
              ↓
         Action Plan
              ↓
      Customer Response
        """

        if conversation_history is None:
            conversation_history = []

        # ----------------------------------------------------
        # Step 1: Route current customer request
        # ----------------------------------------------------

        decision = self.router.route(
            message
        )

        department = (
            decision.department.name
        )

        reasoning = (
            decision.reasoning
        )

        # ----------------------------------------------------
        # Step 2: Generate action plan
        # ----------------------------------------------------

        result = self.planner.generate_plan(
            message,
            department
        )

        retrieved_sops = result.get(
            "retrieved_sops",
            []
        )

        plan = result.get(
            "plan",
            ""
        )

        # ----------------------------------------------------
        # Step 3: Generate customer response
        #
        # Conversation history is used HERE.
        # ----------------------------------------------------

        customer_response = (
            self.generate_customer_response(
                message=message,
                department=department,
                reasoning=reasoning,
                plan=plan,
                conversation_history=conversation_history,
            )
        )

        # ----------------------------------------------------
        # Step 4: Return complete result
        # ----------------------------------------------------

        return {

            "message": message,

            "department": department,

            "reasoning": reasoning,

            "retrieved_sops": retrieved_sops,

            "plan": plan,

            "customer_response": customer_response,
        }


# ============================================================
# Interactive terminal application
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER SUPPORT AI AGENT")
    print("=" * 70)

    agent = CustomerSupportAgent()

    print(
        "\nType a customer message."
    )

    print(
        "Type 'exit' to stop."
    )

    # --------------------------------------------------------
    # Terminal conversation memory
    # --------------------------------------------------------

    conversation_history = []

    while True:

        print(
            "\n" + "-" * 70
        )

        message = input(
            "Customer: "
        ).strip()

        if not message:
            continue

        if message.lower() == "exit":

            print(
                "\nExiting Customer Support Agent."
            )

            break

        print(
            "\nAnalyzing customer request..."
        )

        try:

            result = (
                agent.handle_customer_message(
                    message,
                    conversation_history=conversation_history,
                )
            )

            # ------------------------------------------------
            # Save customer message
            # ------------------------------------------------

            conversation_history.append(
                {
                    "role": "customer",
                    "content": message,
                }
            )

            # ------------------------------------------------
            # Save assistant response
            # ------------------------------------------------

            conversation_history.append(
                {
                    "role": "assistant",
                    "content": result[
                        "customer_response"
                    ],
                }
            )

            # ------------------------------------------------
            # Customer response
            # ------------------------------------------------

            print(
                "\nCUSTOMER SUPPORT RESPONSE"
            )

            print(
                "-" * 70
            )

            print(
                result[
                    "customer_response"
                ]
            )

            # ------------------------------------------------
            # Department
            # ------------------------------------------------

            print(
                "\nDEPARTMENT"
            )

            print(
                "-" * 70
            )

            print(
                result["department"]
            )

            # ------------------------------------------------
            # Routing reason
            # ------------------------------------------------

            print(
                "\nROUTING REASON"
            )

            print(
                "-" * 70
            )

            print(
                result["reasoning"]
            )

            # ------------------------------------------------
            # Retrieved SOPs
            # ------------------------------------------------

            print(
                "\nRETRIEVED SOPs"
            )

            print(
                "-" * 70
            )

            for rank, sop in enumerate(
                result["retrieved_sops"],
                1,
            ):

                print(
                    f"{rank}. "
                    f"{sop['sop_id']} "
                    f"(score="
                    f"{sop['score']:.4f})"
                )

            # ------------------------------------------------
            # Action plan
            # ------------------------------------------------

            print(
                "\nACTION PLAN"
            )

            print(
                "-" * 70
            )

            print(
                result["plan"]
            )

        except Exception as e:

            print(
                "\nERROR:"
            )

            print(e)