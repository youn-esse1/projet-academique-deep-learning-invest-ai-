import pytest
from src.blockchain.ledger import HashLedger


def test_hash_chain_round_trip(tmp_path):
    ledger = HashLedger()
    ledger.append('PREDICTION', {'return': 0.01}, timestamp='2026-10-05T00:00:00Z')
    ledger.append('PAPER_TRADE', {'side': 'BUY', 'qty': 3}, timestamp='2026-10-06T00:00:00Z')
    path = tmp_path / 'ledger.jsonl'
    ledger.save_jsonl(path)
    loaded = HashLedger.load_jsonl(path)
    assert loaded.verify()
    assert len(loaded.blocks) == 2
    with pytest.raises(FileExistsError):
        ledger.save_jsonl(path)
    loaded.blocks[0]['details']['return'] = 0.9
    assert not loaded.verify()
