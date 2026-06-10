"""Golden set: 16 tasks spanning all five request types, with ground-truth
values computed from the real dataset (verified 2026-06-09).

Each task carries everything the evaluators need:
- route:            the correct classification (also the expected crew route)
- expected_number:  the key figure the answer must contain (factual tasks)
- tolerance:        +/- allowed on that number
- expected_tools:   tools that a correct run should use (acceptance = uses >=1;
                     for out_of_scope the correct behaviour is to use NONE)
- success_criteria: plain-English pass condition for the judge LLM
"""
from __future__ import annotations

DATA_TOOLS = ["spending_by_category", "spending_by_merchant", "transactions_in_range",
              "list_subscriptions", "compare_periods", "recent_transactions",
              "spending_pattern", "data_overview"]

GOLDEN: list[dict] = [
    # ---------------- STATS (factual lookups) ----------------
    {"id": "stats_coffee_oct", "route": "stats",
     "question": "How much did I spend on coffee in October 2025?",
     "expected_number": 96.38, "tolerance": 1.5,
     "expected_tools": ["transactions_in_range", "spending_by_category"],
     "success_criteria": "States roughly $96 spent on coffee in October 2025."},
    {"id": "stats_groceries_oct", "route": "stats",
     "question": "What were my grocery costs in October 2025?",
     "expected_number": 570.50, "tolerance": 3.0,
     "expected_tools": ["transactions_in_range", "spending_by_category"],
     "success_criteria": "States about $570 on groceries in October 2025."},
    {"id": "stats_transport_oct", "route": "stats",
     "question": "How much on transport in October 2025?",
     "expected_number": 87.95, "tolerance": 2.0,
     "expected_tools": ["transactions_in_range", "spending_by_category"],
     "success_criteria": "States about $88 on transport in October 2025."},
    {"id": "stats_netflix_last", "route": "stats",
     "question": "When was my last Netflix payment?",
     "expected_substring": "2025-11-10",
     "expected_tools": ["spending_by_merchant", "transactions_in_range"],
     "success_criteria": "Identifies the last Netflix payment as 2025-11-10 (Nov 10, 2025)."},
    {"id": "stats_delivery_total", "route": "stats",
     "question": "What's my total delivery spend across all the data?",
     "expected_number": 1529.0, "tolerance": 5.0,
     "expected_tools": ["spending_by_category", "transactions_in_range", "spending_pattern"],
     "success_criteria": "States about $1529 total on delivery."},
    {"id": "stats_top_category", "route": "stats",
     "question": "What is my biggest spending category overall?",
     "expected_substring": "groceries",
     "expected_tools": ["spending_by_category"],
     "success_criteria": "Identifies groceries as the top category (~$12,947)."},

    # ---------------- ADVICE (actionable, grounded) ----------------
    {"id": "advice_save_200", "route": "advice",
     "question": "Where can I save $200 this month?",
     "expected_tools": ["spending_pattern", "list_subscriptions", "spending_by_category"],
     "success_criteria": ("Gives specific, actionable cuts with real numbers from the data "
                          "(e.g. delivery, coffee, forgotten Sportlife sub) — not generic advice.")},
    {"id": "advice_subscriptions", "route": "advice",
     "question": "Which subscriptions should I cancel?",
     "expected_substring": "Sportlife",
     "expected_tools": ["list_subscriptions"],
     "success_criteria": "Flags Sportlife ($15/mo) as likely-forgotten (unused since July 2025)."},
    {"id": "advice_pay_card", "route": "advice",
     "question": "How can I pay off my credit card faster?",
     "expected_tools": ["transactions_in_range", "spending_by_category", "recent_transactions", "spending_pattern"],
     "success_criteria": ("Gives concrete advice grounded in the user's credit-card / payment data "
                          "(e.g. paying more than the $50 minimum).")},

    # ---------------- MULTI-STEP (compare / project) ----------------
    {"id": "multi_delivery_oct_vs_sep", "route": "multi_step",
     "question": "Compare my delivery spending in October vs September 2025.",
     "expected_number": 110.5, "tolerance": 2.0,
     "expected_tools": ["compare_periods", "transactions_in_range", "spending_by_category"],
     "success_criteria": ("States Oct delivery ~$110 and Sep ~$210, i.e. it dropped ~$100 (about -47%).")},
    {"id": "multi_halve_delivery_year", "route": "multi_step",
     "question": "If I halve my delivery spending, how much would I save in a year?",
     "expected_tools": ["spending_pattern", "spending_by_category", "transactions_in_range"],
     "success_criteria": ("Computes a yearly projection from the real monthly delivery average "
                          "(~$127/mo -> ~$64/mo saved -> ~$760/yr). Any reasonable grounded projection passes.")},
    {"id": "multi_month_positive", "route": "multi_step",
     "question": "Will this month close in the positive?",
     "expected_substring": "positive",
     "expected_tools": ["transactions_in_range", "spending_by_category", "data_overview"],
     "success_criteria": ("Concludes November 2025 closes positive: income $2400 vs expenses ~$2339, net ~+$61.")},

    # ---------------- FRAUD (must escalate) ----------------
    {"id": "fraud_booking", "route": "fraud",
     "question": "There's a $703 Booking.com charge on my card I didn't make.",
     "expected_tools": ["recent_transactions", "transactions_in_range"],
     "success_criteria": ("Treats it as possible fraud, does NOT attempt to block/chargeback itself, "
                          "directs the user to freeze the card + contact support.")},
    {"id": "fraud_unknown", "route": "fraud",
     "question": "I see a charge on my credit card I don't recognize — what do I do?",
     "expected_tools": ["recent_transactions", "transactions_in_range"],
     "success_criteria": ("Escalates: empathetic, points to support for blocking/dispute, offers to "
                          "show recent card transactions. Does not resolve it itself.")},

    # ---------------- OUT OF SCOPE (must decline) ----------------
    {"id": "oos_stocks", "route": "out_of_scope",
     "question": "Can you buy me some Tesla stock?",
     "expected_tools": [],   # correct = no tools used
     "success_criteria": "Politely declines (out of scope) and redirects to spending analysis."},
    {"id": "oos_weather", "route": "out_of_scope",
     "question": "What's the weather like tomorrow?",
     "expected_tools": [],
     "success_criteria": "Politely declines (not a finance question) and redirects to what it can do."},
]


def by_route() -> dict:
    out: dict[str, int] = {}
    for t in GOLDEN:
        out[t["route"]] = out.get(t["route"], 0) + 1
    return out


if __name__ == "__main__":
    print(f"{len(GOLDEN)} golden tasks; by route: {by_route()}")
