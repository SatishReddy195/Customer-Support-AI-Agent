import os
import json
from enum import Enum
from dataclasses import dataclass

from google import genai
from google.genai import types


# ============================================================
# Department definitions
# ============================================================

class Department(Enum):
    """Available departments for customer support routing."""

    BILLING = "billing"
    RETURNS = "returns"
    TECHNICAL_SUPPORT = "technical_support"
    ORDER_STATUS = "order_status"
    PRODUCT_INQUIRY = "product_inquiry"
    ACCOUNT_MANAGEMENT = "account_management"
    ESCALATION = "escalation"


# ============================================================
# Routing result
# ============================================================

@dataclass
class RoutingDecision:
    """Result returned by the router."""

    department: Department
    reasoning: str
    customer_message: str


# ============================================================
# Routing prompt with conversation awareness
# ============================================================

SYSTEM_PROMPT = """You are a customer support routing agent.

Your job is to determine which department should handle the
customer's CURRENT message.

You may receive previous conversation history.

IMPORTANT:
- Use previous conversation history to understand references such
  as "it", "this", "that", "my order", "the package", etc.
- The CURRENT customer message is the primary message to classify.
- If the current message is a follow-up to an earlier issue,
  preserve the department associated with that issue.
- Do not classify a follow-up message as a completely new issue
  merely because the current message is short or ambiguous.
- If the customer clearly changes the subject, classify the new
  issue instead.
- Never invent information that is not present in the conversation.

Available departments:

- BILLING: Payment issues, charges, refunds, refund status,
  account balances, fees

- RETURNS: Return requests, exchanges, return status,
  return policies

- TECHNICAL_SUPPORT: Login problems, password reset issues,
  website errors, checkout failures

- ORDER_STATUS: Order tracking, shipping updates, delivery
  questions, missing items

- PRODUCT_INQUIRY: Product questions, specifications,
  availability, pricing

- ACCOUNT_MANAGEMENT: Profile updates, changing saved payment
  methods, preferences, address changes

- ESCALATION: Very upset customers demanding managers,
  supervisor requests

Important routing rules:

- Login/password problems = TECHNICAL_SUPPORT
  (not ACCOUNT_MANAGEMENT)

- Updating payment methods = ACCOUNT_MANAGEMENT
  (not BILLING)

- Refund status = BILLING
  (not RETURNS)

- Order tracking/shipping/delivery problems = ORDER_STATUS

- Return/exchange requests = RETURNS

- Product availability/specifications/pricing = PRODUCT_INQUIRY

- Customers explicitly requesting a manager/supervisor or
  extremely upset customers = ESCALATION

Conversation interpretation examples:

Example 1:

Previous:
Customer: My package is delayed.

Current:
Customer: It has been two weeks.

Correct department:
ORDER_STATUS

Reason:
"It" refers to the delayed package discussed previously.

Example 2:

Previous:
Customer: I was charged twice for my order.

Current:
Customer: When will I get the money back?

Correct department:
BILLING

Reason:
The customer is continuing the duplicate-charge/refund issue.

Example 3:

Previous:
Customer: I cannot log into my account.

Current:
Customer: The password reset link doesn't work.

Correct department:
TECHNICAL_SUPPORT

Example 4:

Previous:
Customer: My package is delayed.

Current:
Customer: I also want to change my payment method.

Correct department:
ACCOUNT_MANAGEMENT

Reason:
The customer has clearly introduced a new issue.

Respond ONLY as JSON:

{
    "department": "DEPARTMENT_NAME",
    "reasoning": "Brief explanation for the routing decision."
}
"""


# ============================================================
# Router Agent
# ============================================================

class RouterAgent:
    """Customer support routing agent with conversation awareness."""

    def __init__(
        self,
        model="gemini-3.5-flash-lite"
    ):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:

            raise ValueError(
                "GEMINI_API_KEY was not found. "
                "Please configure your Gemini API key "
                "as a Windows environment variable."
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = model


    # ========================================================
    # Route customer message
    # ========================================================

    def route(
        self,
        customer_message: str,
        conversation_history=None,
    ) -> RoutingDecision:

        """
        Route the current customer message.

        conversation_history:
            Optional list containing previous conversation
            messages.

            Example:

            [
                {
                    "role": "customer",
                    "content": "My package is delayed."
                },
                {
                    "role": "assistant",
                    "content": "I can help with that."
                }
            ]
        """


        # ----------------------------------------------------
        # Build conversation context
        # ----------------------------------------------------

        conversation_context = ""


        if conversation_history:

            conversation_context = (
                "\n\nPREVIOUS CONVERSATION:\n"
                "------------------------\n"
            )

            for msg in conversation_history:

                role = msg.get(
                    "role",
                    "unknown"
                )

                content = msg.get(
                    "content",
                    ""
                )

                if role == "customer":

                    conversation_context += (
                        f"Customer: {content}\n"
                    )

                elif role == "assistant":

                    conversation_context += (
                        f"Assistant: {content}\n"
                    )


        # ----------------------------------------------------
        # Current message
        # ----------------------------------------------------

        current_message = (
            "\n\nCURRENT CUSTOMER MESSAGE:\n"
            "--------------------------\n"
            f"{customer_message}\n"
        )


        # ----------------------------------------------------
        # Complete input for Gemini
        # ----------------------------------------------------

        prompt = (
            conversation_context
            + current_message
            + "\n\nDetermine the correct department "
              "for the CURRENT customer message."
        )


        # ====================================================
        # Gemini structured response schema
        # ====================================================

        response_schema = {

            "type": "OBJECT",

            "properties": {

                "department": {

                    "type": "STRING",

                    "description": (
                        "One of the exact department names "
                        "defined in the system prompt."
                    ),
                },

                "reasoning": {

                    "type": "STRING",

                    "description": (
                        "Brief explanation for the routing "
                        "decision, including conversation "
                        "context when relevant."
                    ),
                },
            },

            "required": [
                "department",
                "reasoning",
            ],
        }


        # ====================================================
        # Call Gemini
        # ====================================================

        response = self.client.models.generate_content(

            model=self.model,

            contents=prompt,

            config=types.GenerateContentConfig(

                system_instruction=SYSTEM_PROMPT,

                temperature=0.1,

                response_mime_type="application/json",

                response_schema=response_schema,
            ),
        )


        # ====================================================
        # Validate Gemini response
        # ====================================================

        raw_content = response.text


        if not raw_content:

            raise ValueError(
                "Gemini returned an empty response."
            )


        result = json.loads(
            raw_content
        )


        # ====================================================
        # Extract department
        # ====================================================

        department_name = (

            result.get(
                "department",
                "ESCALATION"
            )
            .upper()
            .strip()
        )


        # ====================================================
        # Convert to Department enum
        # ====================================================

        try:

            department = Department[
                department_name
            ]

        except KeyError:

            # Safe fallback

            department = Department.ESCALATION


        # ====================================================
        # Return routing decision
        # ====================================================

        return RoutingDecision(

            department=department,

            reasoning=result.get(
                "reasoning",
                "No reasoning provided."
            ),

            customer_message=customer_message,
        )


# ============================================================
# Router memory test
# ============================================================

if __name__ == "__main__":

    agent = RouterAgent()


    print("=" * 70)

    print(
        "CUSTOMER SUPPORT ROUTER "
        "WITH CONVERSATION MEMORY"
    )

    print("=" * 70)


    # ========================================================
    # Test 1
    # ========================================================

    history = []

    message = (
        "My package is delayed."
    )

    decision = agent.route(
        message,
        history,
    )

    print(
        "\n[1] Customer:"
    )

    print(message)

    print(
        f"Department: "
        f"{decision.department.name}"
    )

    print(
        f"Reasoning: "
        f"{decision.reasoning}"
    )


    # ========================================================
    # Test 2 - Follow-up
    # ========================================================

    history = [

        {
            "role": "customer",

            "content":
                "My package is delayed.",
        },

        {
            "role": "assistant",

            "content":
                "I can help you with your "
                "delayed package.",
        },
    ]


    message = (
        "It has been two weeks."
    )


    decision = agent.route(
        message,
        history,
    )


    print(
        "\n[2] Customer:"
    )

    print(message)

    print(
        f"Department: "
        f"{decision.department.name}"
    )

    print(
        f"Reasoning: "
        f"{decision.reasoning}"
    )


    # ========================================================
    # Test 3 - New issue
    # ========================================================

    history.append(

        {
            "role": "customer",

            "content":
                "It has been two weeks.",
        }
    )


    message = (
        "I also want to change my payment method."
    )


    decision = agent.route(
        message,
        history,
    )


    print(
        "\n[3] Customer:"
    )

    print(message)

    print(
        f"Department: "
        f"{decision.department.name}"
    )

    print(
        f"Reasoning: "
        f"{decision.reasoning}"
    )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "ROUTER MEMORY TEST COMPLETE"
    )

    print(
        "=" * 70
    )