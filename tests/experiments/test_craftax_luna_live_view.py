import json

from carl.icl.api import request_cache_digest
from scripts import craftax_luna_live_view as viewer


def test_native_feed_keeps_public_observation_and_applied_history_separate(tmp_path, monkeypatch):
    trial = "1" * 64
    observation = {"crop_9x11": ["." * 11] * 9, "tick": 12, "level": 1, "at": [5, 6],
                   "face": "R", "hud": {"health": 9}, "stock_nonzero": {"wood": 1}}
    payload = {"model": viewer.MODEL, "metadata": {"component": "native_policy", "trial_id": trial},
               "input": [{"content": "Primitive keys: R=RIGHT !=DO"},
                         {"content": json.dumps({"view": observation, "policy_notes": "private"})}]}
    request = {"endpoint": "responses", "payload": payload}
    digest = request_cache_digest(request)
    (tmp_path / f"{digest}.json").write_text(json.dumps({"request_hash": digest, "request": request,
                                                         "response_id": "reply"}))
    monkeypatch.setattr(viewer, "CACHE", tmp_path)
    viewer.decode_observation.cache_clear()
    events = [
        {"index": 0, "phase": "search", "type": "queue_pop", "priority": [.25, .6], "depth": 2},
        {"index": 1, "phase": "search", "type": "action", "requested": "R!",
         "step_log": [{"executed": True, "applied": "RIGHT", "tick": 13, "floor": 1,
                       "position": [5, 7], "vitals": {"health": 9}}],
         "feedback": {"stop": "intent_hit", "discarded": "!"}, "notes": "private",
         "response": {"request_sha256": digest, "response_id": "reply"}},
        {"index": 2, "phase": "live", "type": "action",
         "response": {"request_sha256": digest, "response_id": "foreign_reply"}},
        {"index": 3, "phase": "search", "type": "forced_ticks",
         "step_log": [{"executed": False, "applied": "NOOP", "tick": 14, "floor": 1,
                       "position": [5, 7], "vitals": {"health": 10}, "native_ticks": 1, "automatic_ticks": 1}]},
    ]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in events) + '{"index":3')
    search, live = viewer.frames(trace, trial).values()
    assert len(search) == 3 and len(live) == 1
    action = search[1]
    assert action["view"]["tick"] == 12 and action["after"]["tick"] == 13
    assert action["priority"] == [.25, .6] and action["depth"] == 2
    assert action["requested"] == ["RIGHT", "DO"] and action["executed"] == ["RIGHT"]
    assert action["discarded_count"] == 1 and live[0]["view"] is None
    assert "private" not in json.dumps(action)
    automatic = search[2]
    assert automatic["executed"] == [] and automatic["automatic_ticks"] == automatic["world_ticks"] == 1
    assert automatic["after"]["tick"] == 14 and automatic["after"]["health"] == 10
