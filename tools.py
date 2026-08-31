# ============================================================
# Customer Support Tools
# ============================================================

def get_order_details(order_id: str):
    """
    Simulated order lookup.
    """

    orders = {
        "ORD1001": {
            "order_id": "ORD1001",
            "status": "Shipped",
            "product": "Wireless Headphones",
            "tracking_number": "TRK123456",
            "estimated_delivery": "2026-09-02",
        },

        "ORD1002": {
            "order_id": "ORD1002",
            "status": "Delivered",
            "product": "Running Shoes",
            "tracking_number": "TRK789012",
            "estimated_delivery": "Delivered",
        },

        "ORD1003": {
            "order_id": "ORD1003",
            "status": "Processing",
            "product": "Bluetooth Speaker",
            "tracking_number": None,
            "estimated_delivery": "2026-09-04",
        },
    }

    return orders.get(
        order_id.upper(),
        {
            "error": "Order not found.",
            "order_id": order_id,
        },
    )


# ============================================================
# Track order
# ============================================================

def track_order(order_id: str):
    """
    Simulated shipment tracking.
    """

    order = get_order_details(order_id)

    if "error" in order:
        return order

    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "tracking_number": order["tracking_number"],
        "estimated_delivery": order[
            "estimated_delivery"
        ],
    }


# ============================================================
# Check payment
# ============================================================

def check_payment(order_id: str):
    """
    Simulated payment lookup.
    """

    payments = {
        "ORD1001": {
            "order_id": "ORD1001",
            "payment_status": "PAID",
            "amount": 89.99,
            "payment_method": "Credit Card",
            "duplicate_charge": False,
        },

        "ORD1002": {
            "order_id": "ORD1002",
            "payment_status": "PAID",
            "amount": 129.99,
            "payment_method": "Debit Card",
            "duplicate_charge": True,
        },

        "ORD1003": {
            "order_id": "ORD1003",
            "payment_status": "PENDING",
            "amount": 49.99,
            "payment_method": "Credit Card",
            "duplicate_charge": False,
        },
    }

    return payments.get(
        order_id.upper(),
        {
            "error": "Payment information not found.",
            "order_id": order_id,
        },
    )


# ============================================================
# Check refund status
# ============================================================

def check_refund_status(order_id: str):
    """
    Simulated refund lookup.
    """

    refunds = {
        "ORD1001": {
            "order_id": "ORD1001",
            "refund_status": "No refund requested",
        },

        "ORD1002": {
            "order_id": "ORD1002",
            "refund_status": "Processing",
            "refund_amount": 129.99,
            "estimated_days": "3-5 business days",
        },

        "ORD1003": {
            "order_id": "ORD1003",
            "refund_status": "Completed",
            "refund_amount": 49.99,
        },
    }

    return refunds.get(
        order_id.upper(),
        {
            "error": "Refund information not found.",
            "order_id": order_id,
        },
    )


# ============================================================
# Check product inventory
# ============================================================

def check_product_inventory(
    product_name: str
):
    """
    Simulated product inventory lookup.
    """

    inventory = {
        "wireless headphones": {
            "product": "Wireless Headphones",
            "available": True,
            "quantity": 15,
        },

        "bluetooth speaker": {
            "product": "Bluetooth Speaker",
            "available": True,
            "quantity": 8,
        },

        "running shoes": {
            "product": "Running Shoes",
            "available": False,
            "quantity": 0,
        },
    }

    product = inventory.get(
        product_name.lower()
    )

    if product:
        return product

    return {
        "error": "Product not found.",
        "product": product_name,
    }


# ============================================================
# Issue refund
# ============================================================

def issue_refund(
    order_id: str,
    amount: float,
    reason: str,
):
    """
    Simulated refund operation.

    IMPORTANT:
    This does NOT process a real payment.
    It only simulates the operation.
    """

    if amount <= 0:

        return {
            "success": False,
            "message": "Refund amount must be greater than zero.",
        }

    if amount > 500:

        return {
            "success": False,
            "message": (
                "Refund exceeds $500. "
                "Finance approval is required."
            ),
        }

    return {
        "success": True,
        "order_id": order_id,
        "refund_amount": amount,
        "reason": reason,
        "status": "Refund initiated",
        "message": (
            "Refund has been simulated successfully."
        ),
    }


# ============================================================
# Test tools
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER SUPPORT TOOLS TEST")
    print("=" * 70)

    print("\n1. ORDER LOOKUP")
    print("-" * 70)

    print(
        get_order_details("ORD1001")
    )

    print("\n2. ORDER TRACKING")
    print("-" * 70)

    print(
        track_order("ORD1001")
    )

    print("\n3. PAYMENT CHECK")
    print("-" * 70)

    print(
        check_payment("ORD1002")
    )

    print("\n4. REFUND STATUS")
    print("-" * 70)

    print(
        check_refund_status("ORD1002")
    )

    print("\n5. PRODUCT INVENTORY")
    print("-" * 70)

    print(
        check_product_inventory(
            "wireless headphones"
        )
    )

    print("\n6. REFUND")
    print("-" * 70)

    print(
        issue_refund(
            "ORD1002",
            129.99,
            "DUPLICATE_CHARGE",
        )
    )

    print("\n" + "=" * 70)
    print("TOOLS TEST COMPLETE")
    print("=" * 70)