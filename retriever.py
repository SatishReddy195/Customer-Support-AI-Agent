import os
import glob
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# ============================================================
# Configuration
# ============================================================

SOPS_DIRECTORY = (
    Path(__file__).parent
    / "data"
    / "sops"
)


# ============================================================
# Department → Preferred SOP Mapping
# ============================================================
#
# This prevents generic SOPs such as account security from
# dominating retrieval for unrelated departments.
#
# The SOP filenames are matched by keyword, so this works
# with your existing SOP files without requiring their exact
# contents to be modified.
# ============================================================

DEPARTMENT_SOP_HINTS = {

    "BILLING": [
        "BILLING",
        "PAYMENT",
        "CHARGEBACK",
        "REFUND",
        "FRAUD",
    ],

    "RETURNS": [
        "RETURN",
        "EXCHANGE",
        "REFUND",
    ],

    "TECHNICAL_SUPPORT": [
        "TECHNICAL",
        "TECH",
        "LOGIN",
        "PASSWORD",
        "ACCOUNT",
        "CHECKOUT",
    ],

    "ORDER_STATUS": [
        "ORDER",
        "SHIPPING",
        "DELIVERY",
        "TRACKING",
        "STATUS",
        "MISSING",
    ],

    "PRODUCT_INQUIRY": [
        "PRODUCT",
        "INVENTORY",
        "AVAILABILITY",
        "PRICING",
        "SPECIFICATION",
        "WARRANTY",
    ],

    "ACCOUNT_MANAGEMENT": [
        "ACCOUNT",
        "PROFILE",
        "SECURITY",
        "PAYMENT_METHOD",
        "ADDRESS",
    ],

    "ESCALATION": [
        "ESCALATION",
        "COMPLAINT",
        "CHARGEBACK",
        "FRAUD",
    ],
}


# ============================================================
# Department → Query Keywords
# ============================================================
#
# These are used to improve retrieval when the customer's
# message contains common customer-support terminology.
# ============================================================

DEPARTMENT_KEYWORDS = {

    "BILLING": [
        "charged",
        "charge",
        "charged twice",
        "duplicate charge",
        "payment",
        "refund",
        "money",
        "billing",
        "fee",
        "invoice",
        "credit",
        "debit",
    ],

    "RETURNS": [
        "return",
        "returns",
        "exchange",
        "replace",
        "replacement",
        "send back",
        "doesn't fit",
        "wrong size",
    ],

    "TECHNICAL_SUPPORT": [
        "login",
        "log in",
        "password",
        "forgot password",
        "reset password",
        "error",
        "website",
        "checkout",
        "not working",
        "technical",
    ],

    "ORDER_STATUS": [
        "order",
        "package",
        "parcel",
        "shipping",
        "shipped",
        "delivery",
        "delivered",
        "tracking",
        "track",
        "where is my package",
        "missing",
        "late",
        "delayed",
    ],

    "PRODUCT_INQUIRY": [
        "product",
        "available",
        "availability",
        "stock",
        "in stock",
        "price",
        "pricing",
        "specification",
        "features",
        "model",
    ],

    "ACCOUNT_MANAGEMENT": [
        "account",
        "profile",
        "address",
        "change address",
        "payment method",
        "card",
        "preferences",
        "personal information",
    ],

    "ESCALATION": [
        "manager",
        "supervisor",
        "complaint",
        "lawyer",
        "legal",
        "ridiculous",
        "unacceptable",
        "escalate",
    ],
}


# ============================================================
# Text normalization
# ============================================================

def normalize_text(text):
    """
    Normalize text for BM25 tokenization.

    Keeps useful words while removing punctuation.
    """

    if not text:
        return ""

    text = text.lower()

    # Replace punctuation with spaces.
    text = re.sub(
        r"[^a-z0-9_]+",
        " ",
        text,
    )

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# Tokenization
# ============================================================

def tokenize(text):
    """
    Tokenize normalized text.
    """

    normalized = normalize_text(
        text
    )

    if not normalized:
        return []

    return normalized.split()


# ============================================================
# Load SOPs
# ============================================================

def load_sops(sops_directory=None):
    """
    Load all SOP text files.
    """

    if sops_directory is None:
        sops_directory = str(
            SOPS_DIRECTORY
        )

    sops = {}

    sop_files = glob.glob(
        os.path.join(
            sops_directory,
            "sop_*.txt",
        )
    )

    for filepath in sorted(
        sop_files
    ):

        filename = os.path.basename(
            filepath
        )

        sop_id = filename.replace(
            ".txt",
            "",
        ).upper()

        with open(
            filepath,
            "r",
            encoding="utf-8",
        ) as f:

            content = f.read()

        sops[sop_id] = {
            "filename": filename,
            "content": content,
            "word_count": len(
                content.split()
            ),
        }

    return sops


# ============================================================
# Build BM25 Index
# ============================================================

def build_bm25_index(sops_db):
    """
    Build BM25 index over SOPs.

    The original architecture is preserved, but tokenization
    is improved so punctuation does not interfere with matching.
    """

    sop_ids = list(
        sops_db.keys()
    )

    sop_contents = [
        sops_db[sop_id]["content"]
        for sop_id in sop_ids
    ]

    tokenized_corpus = [
        tokenize(doc)
        for doc in sop_contents
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    return (
        bm25,
        sop_ids,
    )


# ============================================================
# SOP Retriever
# ============================================================

class SOPRetriever:

    def __init__(
        self,
        sops_db,
        bm25_index,
        sop_ids,
        top_k=4,
    ):

        self.sops_db = sops_db

        self.bm25_index = (
            bm25_index
        )

        self.sop_ids = sop_ids

        self.top_k = top_k

    # ========================================================
    # Department relevance
    # ========================================================

    def calculate_department_boost(
        self,
        sop_id,
        department,
    ):
        """
        Give a moderate boost to SOPs whose names clearly
        match the routed department.
        """

        department = (
            department
            .upper()
            .strip()
        )

        sop_id_upper = (
            sop_id.upper()
        )

        hints = (
            DEPARTMENT_SOP_HINTS.get(
                department,
                [],
            )
        )

        if not hints:
            return 0.0

        boost = 0.0

        for hint in hints:

            if hint in sop_id_upper:

                boost += 3.0

        return boost

    # ========================================================
    # Keyword relevance
    # ========================================================

    def calculate_keyword_boost(
        self,
        message,
        department,
        sop_content,
    ):
        """
        Boost SOPs when important customer-support concepts
        occur in both the customer message and the SOP.
        """

        message_lower = (
            message.lower()
        )

        sop_lower = (
            sop_content.lower()
        )

        department = (
            department
            .upper()
            .strip()
        )

        keywords = (
            DEPARTMENT_KEYWORDS.get(
                department,
                [],
            )
        )

        boost = 0.0

        for keyword in keywords:

            if keyword in message_lower:

                if keyword in sop_lower:

                    # Longer phrases are stronger signals.
                    if " " in keyword:

                        boost += 3.0

                    else:

                        boost += 1.0

        return boost

    # ========================================================
    # Exact concept boost
    # ========================================================

    def calculate_concept_boost(
        self,
        message,
        department,
        sop_id,
        sop_content,
    ):
        """
        Stronger semantic hints for common support requests.

        This is intentionally deterministic and transparent.
        """

        message_lower = (
            message.lower()
        )

        sop_lower = (
            sop_content.lower()
        )

        sop_id_lower = (
            sop_id.lower()
        )

        boost = 0.0

        # ----------------------------------------------------
        # Order tracking
        # ----------------------------------------------------

        if department == "ORDER_STATUS":

            order_terms = [
                "package",
                "parcel",
                "tracking",
                "track",
                "shipping",
                "delivery",
                "shipped",
                "where is my order",
                "where is my package",
                "delayed",
                "late",
            ]

            matched = any(
                term in message_lower
                for term in order_terms
            )

            if matched:

                order_sop_terms = [
                    "order",
                    "shipping",
                    "delivery",
                    "tracking",
                    "status",
                    "missing",
                ]

                sop_matches = sum(
                    1
                    for term in order_sop_terms
                    if (
                        term in sop_lower
                        or term in sop_id_lower
                    )
                )

                boost += (
                    sop_matches * 1.5
                )

        # ----------------------------------------------------
        # Billing
        # ----------------------------------------------------

        if department == "BILLING":

            billing_terms = [
                "charged",
                "charge",
                "payment",
                "refund",
                "billing",
                "duplicate",
            ]

            if any(
                term in message_lower
                for term in billing_terms
            ):

                billing_sop_terms = [
                    "billing",
                    "payment",
                    "charge",
                    "refund",
                ]

                sop_matches = sum(
                    1
                    for term in billing_sop_terms
                    if (
                        term in sop_lower
                        or term in sop_id_lower
                    )
                )

                boost += (
                    sop_matches * 1.5
                )

        # ----------------------------------------------------
        # Returns
        # ----------------------------------------------------

        if department == "RETURNS":

            return_terms = [
                "return",
                "exchange",
                "replace",
                "doesn't fit",
                "wrong size",
            ]

            if any(
                term in message_lower
                for term in return_terms
            ):

                if (
                    "return" in sop_lower
                    or "exchange" in sop_lower
                    or "return" in sop_id_lower
                ):

                    boost += 5.0

        # ----------------------------------------------------
        # Technical support
        # ----------------------------------------------------

        if department == "TECHNICAL_SUPPORT":

            technical_terms = [
                "login",
                "log in",
                "password",
                "error",
                "checkout",
                "not working",
            ]

            if any(
                term in message_lower
                for term in technical_terms
            ):

                technical_sop_terms = [
                    "login",
                    "password",
                    "technical",
                    "checkout",
                    "account",
                ]

                sop_matches = sum(
                    1
                    for term in technical_sop_terms
                    if (
                        term in sop_lower
                        or term in sop_id_lower
                    )
                )

                boost += (
                    sop_matches * 1.5
                )

        # ----------------------------------------------------
        # Product inquiry
        # ----------------------------------------------------

        if department == "PRODUCT_INQUIRY":

            product_terms = [
                "stock",
                "available",
                "availability",
                "price",
                "product",
                "specification",
            ]

            if any(
                term in message_lower
                for term in product_terms
            ):

                product_sop_terms = [
                    "product",
                    "inventory",
                    "availability",
                    "pricing",
                    "specification",
                ]

                sop_matches = sum(
                    1
                    for term in product_sop_terms
                    if (
                        term in sop_lower
                        or term in sop_id_lower
                    )
                )

                boost += (
                    sop_matches * 1.5
                )

        return boost

    # ========================================================
    # Retrieve
    # ========================================================

    def retrieve(
        self,
        message,
        department,
    ):
        """
        Retrieve relevant SOPs.

        Final ranking combines:

        1. BM25 relevance
        2. Department-specific SOP boost
        3. Customer-message keyword matching
        4. Strong concept matching
        """

        # ----------------------------------------------------
        # Build BM25 query
        # ----------------------------------------------------

        query = (
            f"{message} {department}"
        )

        tokenized_query = tokenize(
            query
        )

        # ----------------------------------------------------
        # BM25 scores
        # ----------------------------------------------------

        bm25_scores = (
            self.bm25_index.get_scores(
                tokenized_query
            )
        )

        ranked_results = []

        # ----------------------------------------------------
        # Calculate combined score
        # ----------------------------------------------------

        for idx, bm25_score in enumerate(
            bm25_scores
        ):

            sop_id = (
                self.sop_ids[idx]
            )

            content = (
                self.sops_db[
                    sop_id
                ]["content"]
            )

            department_boost = (
                self.calculate_department_boost(
                    sop_id,
                    department,
                )
            )

            keyword_boost = (
                self.calculate_keyword_boost(
                    message,
                    department,
                    content,
                )
            )

            concept_boost = (
                self.calculate_concept_boost(
                    message,
                    department,
                    sop_id,
                    content,
                )
            )

            final_score = (
                float(bm25_score)
                + department_boost
                + keyword_boost
                + concept_boost
            )

            ranked_results.append(
                {
                    "sop_id": sop_id,
                    "bm25_score": float(
                        bm25_score
                    ),
                    "department_boost": float(
                        department_boost
                    ),
                    "keyword_boost": float(
                        keyword_boost
                    ),
                    "concept_boost": float(
                        concept_boost
                    ),
                    "score": float(
                        final_score
                    ),
                    "content": content,
                }
            )

        # ----------------------------------------------------
        # Sort by final relevance
        # ----------------------------------------------------

        ranked_results.sort(
            key=lambda item: item[
                "score"
            ],
            reverse=True,
        )

        # ----------------------------------------------------
        # Return top K
        # ----------------------------------------------------

        retrieved_sops = []

        for item in ranked_results[
            :self.top_k
        ]:

            content = item[
                "content"
            ]

            words = (
                content
                .split()[:1500]
            )

            excerpt = " ".join(
                words
            )

            retrieved_sops.append(
                {
                    "sop_id": item[
                        "sop_id"
                    ],

                    "score": item[
                        "score"
                    ],

                    "bm25_score": item[
                        "bm25_score"
                    ],

                    "department_boost": item[
                        "department_boost"
                    ],

                    "keyword_boost": item[
                        "keyword_boost"
                    ],

                    "concept_boost": item[
                        "concept_boost"
                    ],

                    "excerpt": excerpt,

                    "full_content": content,
                }
            )

        return retrieved_sops


# ============================================================
# Standalone Test
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("IMPROVED SOP BM25 RETRIEVER")
    print("=" * 70)

    # --------------------------------------------------------
    # Load SOPs
    # --------------------------------------------------------

    sops_db = load_sops()

    print(
        f"\nLoaded {len(sops_db)} SOP files."
    )

    print("\nSOP IDs:")

    for sop_id in sops_db:

        print(
            f"  - {sop_id}"
        )

    # --------------------------------------------------------
    # Build BM25
    # --------------------------------------------------------

    (
        bm25_index,
        sop_ids,
    ) = build_bm25_index(
        sops_db
    )

    print(
        f"\n✓ BM25 index built over "
        f"{len(sop_ids)} documents"
    )

    # --------------------------------------------------------
    # Retriever
    # --------------------------------------------------------

    retriever = SOPRetriever(
        sops_db=sops_db,
        bm25_index=bm25_index,
        sop_ids=sop_ids,
        top_k=4,
    )

    # --------------------------------------------------------
    # Test cases
    # --------------------------------------------------------

    test_cases = [

        (
            "I was charged twice for my order!",
            "BILLING",
        ),

        (
            "Where is my package? "
            "It's been 2 weeks!",
            "ORDER_STATUS",
        ),

        (
            "Where is my package? "
            "My order number is ORD1001",
            "ORDER_STATUS",
        ),

        (
            "I want to return these shoes, "
            "they don't fit",
            "RETURNS",
        ),

        (
            "I can't log into my account, "
            "it says password invalid",
            "TECHNICAL_SUPPORT",
        ),

        (
            "Is the blue wireless headphone "
            "in stock?",
            "PRODUCT_INQUIRY",
        ),

    ]

    # --------------------------------------------------------
    # Execute tests
    # --------------------------------------------------------

    for message, department in test_cases:

        print(
            "\n" + "-" * 70
        )

        print(
            f"Customer: {message}"
        )

        print(
            f"Department: {department}"
        )

        print(
            "-" * 70
        )

        results = retriever.retrieve(
            message,
            department,
        )

        for rank, sop in enumerate(
            results,
            1,
        ):

            print(
                f"\n{rank}. "
                f"{sop['sop_id']}"
            )

            print(
                f"   Final Score: "
                f"{sop['score']:.4f}"
            )

            print(
                f"   BM25 Score: "
                f"{sop['bm25_score']:.4f}"
            )

            print(
                f"   Department Boost: "
                f"{sop['department_boost']:.4f}"
            )

            print(
                f"   Keyword Boost: "
                f"{sop['keyword_boost']:.4f}"
            )

            print(
                f"   Concept Boost: "
                f"{sop['concept_boost']:.4f}"
            )

            preview = (
                sop["excerpt"]
                .replace(
                    "\n",
                    " ",
                )
            )

            print(
                f"   Preview: "
                f"{preview[:250]}..."
            )

    print(
        "\n" + "=" * 70
    )

    print(
        "RETRIEVER TEST COMPLETE"
    )

    print(
        "=" * 70
    )