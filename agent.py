import os
import json

from google import genai
from google.genai import types

from router import RouterAgent
from retriever import (
    load_sops,
    build_bm25_index,
    SOPRetriever,
)
from planner import PlanningAgent

from tools import (
    get_order_details,
    track_order,
    check_payment,
    check_refund_status,
    check_product_inventory,
    issue_refund,
)


# ============================================================
# Customer Support Agent
# ============================================================

class CustomerSupportAgent:

    def __init__(
        self,
        model="gemini-3.5-flash-lite",
    ):

        print(
            "Initializing Customer Support Agent..."
        )

        # ----------------------------------------------------
        # Gemini
        # ----------------------------------------------------

        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:

            raise ValueError(
                "GEMINI_API_KEY was not found. "
                "Please configure your Gemini API key."
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = model

        # ----------------------------------------------------
        # Router
        # ----------------------------------------------------

        self.router = RouterAgent(
            model=model
        )

        # ----------------------------------------------------
        # Load SOPs
        # ----------------------------------------------------

        self.sops_db = load_sops()

        print(
            f"Loaded {len(self.sops_db)} SOP files."
        )

        # ----------------------------------------------------
        # Build BM25 index
        # ----------------------------------------------------

        (
            self.bm25_index,
            self.sop_ids,
        ) = build_bm25_index(
            self.sops_db
        )

        print(
            f"BM25 index built over "
            f"{len(self.sop_ids)} SOPs."
        )

        # ----------------------------------------------------
        # Create retriever
        # ----------------------------------------------------

        self.retriever = SOPRetriever(
            sops_db=self.sops_db,
            bm25_index=self.bm25_index,
            sop_ids=self.sop_ids,
            top_k=4,
        )

        # ----------------------------------------------------
        # Create planner
        #
        # IMPORTANT:
        # planner.py does not accept model=
        # ----------------------------------------------------

        self.planner = PlanningAgent(
            self.retriever
        )

        print(
            "Customer Support Agent ready!"
        )

    # ========================================================
    # Gemini Tool Definitions
    # ========================================================

    def get_tool_declarations(self):

        return [

            types.FunctionDeclaration(
                name="get_order_details",
                description=(
                    "Get detailed information about a "
                    "customer order using the order ID."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "order_id": types.Schema(
                            type="STRING",
                            description=(
                                "Customer order ID, "
                                "for example ORD1001."
                            ),
                        ),
                    },
                    required=[
                        "order_id"
                    ],
                ),
            ),

            types.FunctionDeclaration(
                name="track_order",
                description=(
                    "Track a customer's order and return "
                    "shipping status, tracking number and "
                    "estimated delivery."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "order_id": types.Schema(
                            type="STRING",
                            description=(
                                "Customer order ID."
                            ),
                        ),
                    },
                    required=[
                        "order_id"
                    ],
                ),
            ),

            types.FunctionDeclaration(
                name="check_payment",
                description=(
                    "Check payment information for an order, "
                    "including payment status, amount and "
                    "whether a duplicate charge exists."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "order_id": types.Schema(
                            type="STRING",
                            description=(
                                "Customer order ID."
                            ),
                        ),
                    },
                    required=[
                        "order_id"
                    ],
                ),
            ),

            types.FunctionDeclaration(
                name="check_refund_status",
                description=(
                    "Check the refund status for a customer order."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "order_id": types.Schema(
                            type="STRING",
                            description=(
                                "Customer order ID."
                            ),
                        ),
                    },
                    required=[
                        "order_id"
                    ],
                ),
            ),

            types.FunctionDeclaration(
                name="check_product_inventory",
                description=(
                    "Check whether a product is currently "
                    "available and how many units are in stock."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "product_name": types.Schema(
                            type="STRING",
                            description=(
                                "Name of the product."
                            ),
                        ),
                    },
                    required=[
                        "product_name"
                    ],
                ),
            ),

            types.FunctionDeclaration(
                name="issue_refund",
                description=(
                    "Simulate issuing a refund for an order. "
                    "This does not process a real payment."
                ),
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "order_id": types.Schema(
                            type="STRING",
                            description=(
                                "Customer order ID."
                            ),
                        ),
                        "amount": types.Schema(
                            type="NUMBER",
                            description=(
                                "Refund amount."
                            ),
                        ),
                        "reason": types.Schema(
                            type="STRING",
                            description=(
                                "Reason for refund, "
                                "for example DUPLICATE_CHARGE."
                            ),
                        ),
                    },
                    required=[
                        "order_id",
                        "amount",
                        "reason",
                    ],
                ),
            ),
        ]

    # ========================================================
    # Execute Tool
    # ========================================================

    def execute_tool(
        self,
        function_name,
        arguments,
    ):

        print(
            f"\n🔧 TOOL CALL: {function_name}"
        )

        print(
            f"Arguments: {arguments}"
        )

        try:

            # ------------------------------------------------
            # Order details
            # ------------------------------------------------

            if function_name == "get_order_details":

                return get_order_details(
                    arguments["order_id"]
                )

            # ------------------------------------------------
            # Track order
            # ------------------------------------------------

            if function_name == "track_order":

                return track_order(
                    arguments["order_id"]
                )

            # ------------------------------------------------
            # Payment
            # ------------------------------------------------

            if function_name == "check_payment":

                return check_payment(
                    arguments["order_id"]
                )

            # ------------------------------------------------
            # Refund status
            # ------------------------------------------------

            if function_name == "check_refund_status":

                return check_refund_status(
                    arguments["order_id"]
                )

            # ------------------------------------------------
            # Product inventory
            # ------------------------------------------------

            if function_name == "check_product_inventory":

                return check_product_inventory(
                    arguments["product_name"]
                )

            # ------------------------------------------------
            # Issue refund
            # ------------------------------------------------

            if function_name == "issue_refund":

                return issue_refund(
                    order_id=arguments["order_id"],
                    amount=float(
                        arguments["amount"]
                    ),
                    reason=arguments["reason"],
                )

            return {
                "error": (
                    f"Unknown tool: {function_name}"
                )
            }

        except Exception as e:

            return {
                "error": str(e)
            }

    # ========================================================
    # Extract Function Calls
    # ========================================================

    def extract_function_calls(
        self,
        response,
    ):

        function_calls = []

        if not response.candidates:

            return function_calls

        candidate = response.candidates[0]

        if not candidate.content:

            return function_calls

        if not candidate.content.parts:

            return function_calls

        for part in candidate.content.parts:

            if part.function_call:

                function_calls.append(
                    part.function_call
                )

        return function_calls

    # ========================================================
    # Generate Customer Response
    # ========================================================

    def generate_customer_response(
        self,
        message,
        department,
        plan,
        conversation_history=None,
    ):

        conversation_history = (
            conversation_history or []
        )

        # ----------------------------------------------------
        # Build conversation history
        # ----------------------------------------------------

        history_text = ""

        for item in conversation_history:

            role = item.get(
                "role",
                "unknown",
            )

            content = item.get(
                "content",
                "",
            )

            history_text += (
                f"{role.upper()}: {content}\n"
            )

        # ----------------------------------------------------
        # Gemini system instruction
        # ----------------------------------------------------

        system_instruction = """
You are a professional customer support AI agent.

Your job is to help customers using:

1. Conversation history
2. Department routing
3. Retrieved SOP information
4. Action plan
5. Customer-support tools

IMPORTANT RULES:

- Use tools when actual customer/order information is needed.
- Do not invent order information.
- Do not invent tracking numbers.
- Do not invent payment information.
- Do not claim that a refund was processed unless the refund
  tool actually returned a successful result.
- Ask for an order ID when an order-specific lookup is needed
  but the customer has not provided one.
- Use previous conversation messages to understand follow-up
  questions.
- Never expose internal SOP content, BM25 scores, internal
  reasoning, or internal agent analysis to the customer.
- Do not reveal sensitive customer information unnecessarily.
- Be polite, professional and concise.
- If the available tools cannot answer the question, clearly
  explain what information is required.

The available customer-support tools are simulated systems.
They do not connect to a real payment or ecommerce system.
"""

        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------

        prompt = f"""
CUSTOMER CONVERSATION HISTORY:

{history_text}

CURRENT CUSTOMER MESSAGE:

{message}

DEPARTMENT:

{department}

INTERNAL ACTION PLAN:

{plan}

Now help the customer.

If you need order, tracking, payment, refund, or inventory
information, use the appropriate tool.

Return only the customer-facing response.
Do not mention internal analysis.
"""

        # ----------------------------------------------------
        # Tool configuration
        # ----------------------------------------------------

        tool_declarations = (
            self.get_tool_declarations()
        )

        tools = types.Tool(
            function_declarations=tool_declarations
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            tools=[
                tools
            ],
        )

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # We maintain the complete Gemini conversation here.
        #
        # The sequence must remain:
        #
        # USER
        #   ↓
        # MODEL -> function_call
        #   ↓
        # USER -> function_response
        #   ↓
        # MODEL -> function_call
        #   ↓
        # USER -> function_response
        #   ↓
        # MODEL -> final text
        #
        # This prevents the INVALID_ARGUMENT error.
        # ----------------------------------------------------

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=prompt
                    )
                ],
            )
        ]

        # ----------------------------------------------------
        # Tool loop
        # ----------------------------------------------------

        max_tool_rounds = 5

        for round_number in range(
            max_tool_rounds
        ):

            print(
                f"\nGemini processing round "
                f"{round_number + 1}..."
            )

            # ------------------------------------------------
            # Send current conversation to Gemini
            # ------------------------------------------------

            response = (
                self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            )

            # ------------------------------------------------
            # Check function calls
            # ------------------------------------------------

            function_calls = (
                self.extract_function_calls(
                    response
                )
            )

            # ------------------------------------------------
            # No function calls
            #
            # Gemini has produced the final answer.
            # ------------------------------------------------

            if not function_calls:

                final_text = response.text

                if final_text:

                    return final_text

                return (
                    "I apologize, but I was unable to "
                    "generate a response at this time."
                )

            # ------------------------------------------------
            # Add Gemini's function-call response to history
            # ------------------------------------------------

            model_content = (
                response.candidates[0].content
            )

            contents.append(
                model_content
            )

            # ------------------------------------------------
            # Execute each requested function
            # ------------------------------------------------

            function_response_parts = []

            for function_call in function_calls:

                function_name = (
                    function_call.name
                )

                arguments = dict(
                    function_call.args or {}
                )

                result = self.execute_tool(
                    function_name,
                    arguments,
                )

                print(
                    f"🔧 TOOL RESULT: {result}"
                )

                # --------------------------------------------
                # Create Gemini function response
                # --------------------------------------------

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=function_name,
                        response={
                            "result": result
                        },
                    )
                )

            # ------------------------------------------------
            # Add tool results as the immediate next turn
            # ------------------------------------------------

            contents.append(
                types.Content(
                    role="user",
                    parts=function_response_parts,
                )
            )

        # ----------------------------------------------------
        # Maximum tool rounds reached
        # ----------------------------------------------------

        return (
            "I was unable to complete the requested "
            "support operation after several attempts. "
            "Please try again."
        )

    # ========================================================
    # Handle Customer Message
    # ========================================================

    def handle_customer_message(
        self,
        message,
        conversation_history=None,
    ):

        # ----------------------------------------------------
        # STEP 1 — Route customer
        # ----------------------------------------------------

        decision = self.router.route(
            message
        )

        department = (
            decision.department.name
        )

        # ----------------------------------------------------
        # STEP 2 — Generate action plan
        # ----------------------------------------------------

        planning_result = (
            self.planner.generate_plan(
                message,
                department,
            )
        )

        retrieved_sops = (
            planning_result[
                "retrieved_sops"
            ]
        )

        plan = (
            planning_result[
                "plan"
            ]
        )

        # ----------------------------------------------------
        # STEP 3 — Generate customer response
        # ----------------------------------------------------

        customer_response = (
            self.generate_customer_response(
                message=message,
                department=department,
                plan=plan,
                conversation_history=(
                    conversation_history
                    or []
                ),
            )
        )

        # ----------------------------------------------------
        # Return complete result
        # ----------------------------------------------------

        return {

            "message":
                message,

            "customer_response":
                customer_response,

            "department":
                department,

            "reasoning":
                decision.reasoning,

            "retrieved_sops":
                retrieved_sops,

            "plan":
                plan,
        }


# ============================================================
# Command-Line Application
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print(
        "CUSTOMER SUPPORT AI AGENT"
    )
    print("=" * 70)

    agent = CustomerSupportAgent()

    print(
        "\nType a customer message."
    )

    print(
        "Type 'exit' to stop."
    )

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
                    message
                )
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
            # Internal analysis
            # ------------------------------------------------

            print(
                "\nINTERNAL AGENT ANALYSIS"
            )

            print(
                "-" * 70
            )

            print(
                f"Department: "
                f"{result['department']}"
            )

            print(
                "\nRouting Reason:"
            )

            print(
                result["reasoning"]
            )

            # ------------------------------------------------
            # Retrieved SOPs
            # ------------------------------------------------

            print(
                "\nRetrieved SOPs:"
            )

            for rank, sop in enumerate(
                result[
                    "retrieved_sops"
                ],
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

            print(
                e
            )