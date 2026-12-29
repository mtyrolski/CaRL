from scripts.craftax_luna_public_reserve import arrow_reserve_stop


def test_arrow_reserve_blocks_only_the_known_debit():
    start = {"inventory": {"arrows": 2, "bow": 1}}
    after_release = {"inventory": {"arrows": 1, "bow": 1}}
    assert arrow_reserve_stop(start, "SHOOT_ARROW", 1) is None
    assert arrow_reserve_stop(after_release, "SHOOT_ARROW", 1) == "next_shot_would_spend_reserved_arrow"
    assert arrow_reserve_stop(after_release, "NOOP", 1) is None
    assert arrow_reserve_stop(after_release, "SHOOT_ARROW", 0) is None


def test_bow_and_ammunition_requirements_hold_even_without_a_reserve():
    assert arrow_reserve_stop({"inventory": {"arrows": 0, "bow": 1}}, "SHOOT_ARROW", 0) == "bow_or_ammunition_missing"
    assert arrow_reserve_stop({"inventory": {"arrows": 2, "bow": 0}}, "SHOOT_ARROW", 0) == "bow_or_ammunition_missing"
