
from app.core.analytics_helpers import attach_yoy_deltas, to_number
from app.core.security import UserPrincipal, UserRole
from app.database import get_db_connection

_CUSTOMER_WORKFLOW_RANK = {
    "PLACED": 0,
    "ACCEPTED": 1,
    "PROCESSING": 2,
    "PACKED": 3,
    "READY_FOR_PICKUP": 4,
    "HANDED_OVER": 5,
    "IN_TRANSIT": 6,
    "OUT_FOR_DELIVERY": 7,
    "DELIVERED": 8,
}

_CUSTOMER_STATUS_ALIASES = {
    "PENDING": "PLACED",
    "ORDER PLACED": "PLACED",
    "CONFIRMED": "ACCEPTED",
    "SHIPPED": "HANDED_OVER",
    "DELAYED": "IN_TRANSIT",
}

_CUSTOMER_WORKFLOW_LABELS = {
    "PLACED": "Processing",
    "ACCEPTED": "Accepted",
    "PROCESSING": "Processing",
    "PACKED": "Packed",
    "READY_FOR_PICKUP": "Ready for Pickup",
    "HANDED_OVER": "Handed Over",
    "IN_TRANSIT": "In Transit",
    "OUT_FOR_DELIVERY": "Out for Delivery",
    "DELIVERED": "Delivered",
    "CANCELLED": "Cancelled",
}


def _normalize_fulfillment_state(raw_status: str | None) -> str:
    if not raw_status or not str(raw_status).strip():
        return "PLACED"
    upper = str(raw_status).strip().upper().replace("-", "_")
    if upper != "ORDER PLACED":
        upper = "_".join(upper.split())
    return _CUSTOMER_STATUS_ALIASES.get(upper, upper)


def _resolve_effective_order_status(
    current_order_status: str | None,
    seller_statuses: list[str],
    delivery_status: str | None,
) -> str | None:
    candidates = [_normalize_fulfillment_state(s) for s in seller_statuses if s and s.strip()]
    dlv = (
        _normalize_fulfillment_state(delivery_status)
        if delivery_status and str(delivery_status).strip()
        else None
    )

    if not candidates:
        if dlv and dlv != "PLACED":
            candidates = [dlv]
    elif len(candidates) == 1 and candidates[0] != "CANCELLED" and dlv and dlv != "PLACED":
        if _CUSTOMER_WORKFLOW_RANK.get(dlv, -1) > _CUSTOMER_WORKFLOW_RANK.get(candidates[0], -1):
            candidates[0] = dlv

    if not candidates:
        return current_order_status

    active = [st for st in candidates if st != "CANCELLED"]
    if not active:
        return "Cancelled"
    if all(st == "DELIVERED" for st in active):
        return "Delivered"

    ranked = [st for st in active if st in _CUSTOMER_WORKFLOW_RANK]
    if ranked:
        bottleneck = min(ranked, key=lambda st: _CUSTOMER_WORKFLOW_RANK[st])
        derived = _CUSTOMER_WORKFLOW_LABELS.get(bottleneck)
        if derived:
            if current_order_status and str(current_order_status).strip().lower() == "processing":
                return derived
            if _CUSTOMER_WORKFLOW_RANK.get(bottleneck, 0) > _CUSTOMER_WORKFLOW_RANK.get(
                _normalize_fulfillment_state(current_order_status), 0
            ):
                return derived
    return current_order_status


def get_own_customer_orders(
    principal: UserPrincipal,
    limit: int = 10
):
    """
    Retrieve orders belonging only to the authenticated customer.

    Supports two existing order relationships:
    1. Direct mapping: orders.customer_id = app_users.user_id
    2. Profile mapping: orders.customer_id = customers.customer_id
       and customers.app_user_id = app_users.user_id

    The user ID comes exclusively from the verified authentication principal.
    """

    if principal.role != UserRole.CUSTOMER:
        raise PermissionError(
            "Only customers can access their own customer orders."
        )

    if not principal.is_active:
        raise PermissionError(
            "Inactive users cannot access orders."
        )

    limit = max(1, min(int(limit), 20))

    connection = get_db_connection()

    if connection is None:
        raise RuntimeError(
            "Database connection unavailable."
        )

    cursor = None

    try:
        cursor = connection.cursor(dictionary=True)

        # Retrieve orders through either authorized relationship along with latest shipment/seller progress.
        query = """
            SELECT
                o.order_id,
                o.order_date,
                o.order_status,
                o.shipping_method,
                o.final_amount,
                (
                    SELECT s.delivery_status
                    FROM shipments AS s
                    WHERE s.order_id = o.order_id
                    ORDER BY s.updated_at DESC, s.shipment_id DESC
                    LIMIT 1
                ) AS delivery_status,
                (
                    SELECT GROUP_CONCAT(so.status)
                    FROM seller_orders AS so
                    WHERE so.order_id = o.order_id
                ) AS seller_statuses
            FROM orders AS o
            WHERE
                o.customer_id = %s
                OR EXISTS (
                    SELECT 1
                    FROM customers AS c
                    WHERE c.customer_id = o.customer_id
                      AND c.app_user_id = %s
                )
            ORDER BY o.order_date DESC
            LIMIT %s
        """

        cursor.execute(
            query,
            (
                principal.user_id,
                principal.user_id,
                limit
            )
        )

        orders = cursor.fetchall() or []
        for row in orders:
            has_enrichment = ("seller_statuses" in row) or ("delivery_status" in row)
            if not has_enrichment:
                continue
            raw_seller_csv = row.pop("seller_statuses", None)
            seller_statuses = (
                [s.strip() for s in str(raw_seller_csv).split(",") if s.strip()]
                if raw_seller_csv
                else []
            )
            dlv_status = row.get("delivery_status")
            if dlv_status is None:
                row.pop("delivery_status", None)
            row["order_status"] = _resolve_effective_order_status(
                row.get("order_status"),
                seller_statuses,
                dlv_status,
            )

        print(
            f"[ORDER RETRIEVAL DEBUG] "
            f"role={principal.role.value}, "
            f"orders_retrieved={len(orders)}"
        )

        return orders

    finally:
        if cursor:
            cursor.close()

        connection.close()


def get_own_customer_analytics(principal: UserPrincipal) -> dict:
    """
    Retrieve authenticated customer's aggregate spending, yearly YoY trend,
    and own return/refund records. Strictly isolated to principal.user_id.
    """
    if principal.role != UserRole.CUSTOMER:
        raise PermissionError(
            "Only customers can access their own customer analytics."
        )

    if not principal.is_active:
        raise PermissionError(
            "Inactive users cannot access customer analytics."
        )

    connection = get_db_connection()
    if connection is None:
        raise RuntimeError("Database connection unavailable.")

    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)

        ownership_clause = """
            (
                o.customer_id = %s
                OR EXISTS (
                    SELECT 1
                    FROM customers AS c
                    WHERE c.customer_id = o.customer_id
                      AND c.app_user_id = %s
                )
            )
        """

        cursor.execute(
            f"""
            SELECT
                COUNT(DISTINCT o.order_id) AS total_orders,
                COALESCE(SUM(CASE WHEN LOWER(COALESCE(o.order_status, '')) <> 'cancelled' THEN o.final_amount ELSE 0 END), 0) AS total_spent_inr,
                SUM(CASE WHEN LOWER(COALESCE(o.order_status, '')) = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_orders
            FROM orders AS o
            WHERE {ownership_clause}
            """,
            (principal.user_id, principal.user_id),
        )
        summary_row = cursor.fetchone() or {}

        cursor.execute(
            f"""
            SELECT
                LEFT(o.order_date, 4) AS year,
                COUNT(DISTINCT o.order_id) AS orders_count,
                COALESCE(SUM(CASE WHEN LOWER(COALESCE(o.order_status, '')) <> 'cancelled' THEN o.final_amount ELSE 0 END), 0) AS spent_inr
            FROM orders AS o
            WHERE {ownership_clause}
              AND o.order_date IS NOT NULL
              AND LENGTH(o.order_date) >= 4
            GROUP BY LEFT(o.order_date, 4)
            ORDER BY year DESC
            LIMIT 5
            """,
            (principal.user_id, principal.user_id),
        )
        yearly_rows = [
            {
                "year": row["year"],
                "orders_count": to_number(row.get("orders_count"), as_int=True),
                "spent_inr": to_number(row.get("spent_inr")),
            }
            for row in (cursor.fetchall() or [])
        ]

        cursor.execute(
            """
            SELECT
                r.return_id,
                r.order_id,
                r.return_date,
                r.return_reason,
                r.refund_amount,
                r.return_status
            FROM returns AS r
            INNER JOIN orders AS o
                ON o.order_id = r.order_id
            WHERE
                o.customer_id = %s
                OR EXISTS (
                    SELECT 1
                    FROM customers AS c
                    WHERE c.customer_id = o.customer_id
                      AND c.app_user_id = %s
                )
            ORDER BY r.return_date DESC
            LIMIT 10
            """,
            (principal.user_id, principal.user_id),
        )
        own_returns = cursor.fetchall() or []

        return {
            "summary": {
                "total_orders": to_number(summary_row.get("total_orders"), as_int=True),
                "total_spent_inr": to_number(summary_row.get("total_spent_inr")),
                "cancelled_orders": to_number(summary_row.get("cancelled_orders"), as_int=True),
            },
            "yearly_spending": attach_yoy_deltas(
                yearly_rows,
                metric_keys=("spent_inr", "orders_count"),
            ),
            "own_returns": own_returns,
        }
    finally:
        if cursor:
            cursor.close()
        connection.close()
