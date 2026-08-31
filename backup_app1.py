import streamlit as st

from agent import CustomerSupportAgent


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Customer Support AI",
    page_icon="🤖",
    layout="wide",
)


# ============================================================
# Conversation memory
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# Application title
# ============================================================

st.title("🤖 Customer Support AI Agent")

st.write(
    "AI-powered customer support using Gemini, "
    "SOP retrieval, and multi-step planning."
)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header("⚙️ Controls")

    st.write(
        "Use the button below to start a new customer "
        "support conversation."
    )

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# Initialize Customer Support Agent
# ============================================================

@st.cache_resource
def initialize_agent():

    return CustomerSupportAgent()


try:

    agent = initialize_agent()

except Exception as e:

    st.error(
        f"Failed to initialize the Customer Support Agent:\n\n{e}"
    )

    st.stop()


# ============================================================
# Display conversation history
# ============================================================

if st.session_state.messages:

    st.subheader("💬 Conversation")

    for msg in st.session_state.messages:

        if msg["role"] == "customer":

            with st.chat_message("user"):

                st.write(
                    msg["content"]
                )

        elif msg["role"] == "assistant":

            with st.chat_message("assistant"):

                st.write(
                    msg["content"]
                )


# ============================================================
# Customer message input
# ============================================================

message = st.chat_input(
    "Enter the customer's request..."
)


# ============================================================
# Process customer message
# ============================================================

if message:

    message = message.strip()

    if not message:

        st.warning(
            "Please enter a customer message."
        )

        st.stop()


    # ========================================================
    # Display customer message immediately
    # ========================================================

    st.session_state.messages.append(
        {
            "role": "customer",
            "content": message,
        }
    )

    with st.chat_message("user"):

        st.write(message)


    # ========================================================
    # Run Customer Support Agent
    # ========================================================

    with st.chat_message("assistant"):

        with st.spinner(
            "Analyzing customer request..."
        ):

            try:

                result = (
                    agent.handle_customer_message(
                        message
                    )
                )

            except Exception as e:

                st.error(
                    f"An error occurred:\n\n{e}"
                )

                st.stop()


        # ====================================================
        # Customer-facing response
        # ====================================================

        customer_response = result.get(
            "customer_response",
            "I apologize, but I was unable to generate "
            "a response at this time."
        )

        st.write(
            customer_response
        )


        # ====================================================
        # Save AI response to conversation history
        # ====================================================

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": customer_response,
            }
        )


    # ========================================================
    # Internal analysis section
    # ========================================================

    st.divider()

    st.header("🔎 Internal Agent Analysis")


    # ========================================================
    # Department
    # ========================================================

    st.subheader(
        "📌 Department"
    )

    st.success(
        result["department"]
    )


    # ========================================================
    # Routing reason
    # ========================================================

    st.subheader(
        "🧠 Routing Reason"
    )

    st.write(
        result["reasoning"]
    )


    # ========================================================
    # Retrieved SOPs
    # ========================================================

    st.subheader(
        "📚 Relevant SOPs"
    )

    retrieved_sops = result.get(
        "retrieved_sops",
        []
    )

    if retrieved_sops:

        for rank, sop in enumerate(
            retrieved_sops,
            1,
        ):

            sop_id = sop.get(
                "sop_id",
                "Unknown SOP"
            )

            score = sop.get(
                "score",
                0
            )

            with st.expander(
                f"{rank}. {sop_id} "
                f"(BM25 score: {score:.4f})"
            ):

                content = sop.get(
                    "excerpt",
                    sop.get(
                        "content",
                        "No SOP content available."
                    ),
                )

                st.write(
                    content
                )

    else:

        st.info(
            "No relevant SOPs were retrieved."
        )


    # ========================================================
    # Action plan
    # ========================================================

    st.subheader(
        "📝 Recommended Action Plan"
    )

    plan = result.get(
        "plan",
        "No action plan was generated."
    )

    st.markdown(
        plan
    )


    # ========================================================
    # Completion message
    # ========================================================

    st.success(
        "Customer request analyzed successfully."
    )


# ============================================================
# Initial screen
# ============================================================

if not st.session_state.messages:

    st.info(
        "👋 Welcome! Enter a customer support request "
        "in the chat box below to get started."
    )

    st.markdown(
        """
### Example customer requests

- 💳 **Billing:** I was charged twice for my order.
- 📦 **Order Status:** Where is my package? It's been 2 weeks!
- 🔄 **Returns:** I want to return these shoes, they don't fit.
- 🎧 **Product Inquiry:** Is the blue wireless headphone in stock?
- 🔐 **Technical Support:** I can't log into my account.
- 🚨 **Escalation:** I've called three times and nobody helps me!
        """
    )