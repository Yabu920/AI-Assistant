"""Transaction failures cannot partially apply a batch reward."""

import sqlite3

import pytest

from assistant.api.ledger import LedgerConflict, RequestLedger
from assistant.contracts.models import BatchReward


def reward():
    return BatchReward(batch_id="batch", arm_id="zero_shot_1", value=0.5,
                       raw_value=0.2, elapsed_seconds=1, candidate_rewards=(0.5,))


def test_duplicate_batch_under_another_request_is_not_applied_twice(tmp_path):
    ledger = RequestLedger(tmp_path / "state.sqlite3", "experiment")
    ledger.claim("first", "input")
    ledger.finish("first", 200, {"ok": True}, update=reward())
    ledger.claim("second", "input")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.finish("second", 200, {"ok": True}, update=reward())
    assert len(ledger.updates()) == 1
    with pytest.raises(LedgerConflict):
        ledger.claim("second", "input")
    ledger.finish("second", 500, {"error": "duplicate batch"})
    assert ledger.claim("first", "input") == (200, {"ok": True})


def test_response_serialization_failure_rolls_back_reward(tmp_path):
    ledger = RequestLedger(tmp_path / "state.sqlite3", "experiment")
    ledger.claim("request", "input")
    with pytest.raises(ValueError):
        ledger.finish("request", 200, {"invalid": float("nan")}, update=reward())
    assert ledger.updates() == []
    with pytest.raises(LedgerConflict):
        ledger.claim("request", "input")
