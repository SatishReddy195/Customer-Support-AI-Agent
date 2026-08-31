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
# Application title
# ============================================================

st.title("🤖 Customer Support AI Agent")

st.write(
    "AI-powered customer support using Gemini, "
    "SOP retrieval, and multi-step planning."
)


# ============================================================
# Initialize agent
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
# Customer message
# ============================================================

st.subheader("Customer Message")

message = st.text_area(
    "Enter the customer's request:",
    height=150,
    placeholder=(
        "Example: I was charged twice for my order!"
    ),
)


# ============================================================
# Process button
# ============================================================

if st.button(
    "🔍 Analyze Customer Request",
    type="primary",
):

    if not message.strip():

        st.warning(
            "Please enter a customer message."
        )

    else:

        with st.spinner(
            "Analyzing customer request..."
        ):

            try:

                result = (
                    agent.handle_customer_message(
                        message.strip()
                    )
                )

            except Exception as e:

                st.error(
                    f"An error occurred:\n\n{e}"
                )

                st.stop()


        # ====================================================
        # Department
        # ====================================================

        st.divider()

        st.subheader(
            "📌 Department"
        )

        st.success(
            result["department"]
        )


        # ====================================================
        # Routing reasoning
        # ====================================================

        st.subheader(
            "🧠 Routing Reason"
        )

        st.write(
            result["reasoning"]
        )


        # ====================================================
        # Retrieved SOPs
        # ====================================================

        st.subheader(
            "📚 Relevant SOPs"
        )

        for rank, sop in enumerate(
            result["retrieved_sops"],
            1,
        ):

            with st.expander(
                f"{rank}. {sop['sop_id']} "
                f"(BM25 score: {sop['score']:.4f})"
            ):

                st.write(
                    sop.get(
                        "excerpt",
                        sop.get(
                            "content",
                            "No SOP content available."
                        ),
                    )
                )


        # ====================================================
        # Action plan
        # ====================================================

        st.subheader(
            "📝 Recommended Action Plan"
        )

        st.markdown(
            result["plan"]
        )


        # ====================================================
        # Completion
        # ====================================================

        st.success(
            "Customer request analyzed successfully."
        )