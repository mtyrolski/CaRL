"""Check a known arrow debit before a Luna action reaches the simulator."""


def arrow_reserve_stop(view: dict, action: str, minimum_arrows: int) -> str | None:
    """Use current public inventory and the native one-arrow release cost."""
    if minimum_arrows < 0:
        raise ValueError("An arrow reserve must be nonnegative")
    if action != "SHOOT_ARROW":
        return None
    arrows = view["inventory"]["arrows"]
    if not view["inventory"]["bow"] or arrows == 0:
        return "bow_or_ammunition_missing"
    if arrows - 1 < minimum_arrows:
        return "next_shot_would_spend_reserved_arrow"
    return None
