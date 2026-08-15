"""Shared helpers used by the Flask views."""

TIME_FIELD = "time"
AMOUNT_FIELD = "amt"


def parse_transaction(source):
    """
    Read the transaction time and amount from a mapping.

    Works for form data, query arguments and parsed JSON bodies.
    Raises ValueError when a field is missing or not numeric.
    """

    try:
        time = float(source[TIME_FIELD])
        amount = float(source[AMOUNT_FIELD])

    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid transaction input.")

    return time, amount
