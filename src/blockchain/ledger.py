"""Tamper-evident single-node SHA-256 hash-chain audit log.

This is a blockchain DEMONSTRATION, not a distributed/consensus-based ledger.
Anyone who can rewrite the entire file could replace all hashes; retain snapshots.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def hash_block(content):
    return hashlib.sha256(canonical(content).encode('utf-8')).hexdigest()


class HashLedger:
    def __init__(self):
        self.blocks = []

    def append(self, event_type, details, timestamp=None):
        core = {
            'index': len(self.blocks),
            'timestamp_utc': timestamp or datetime.now(timezone.utc).isoformat(),
            'previous_hash': self.blocks[-1]['hash'] if self.blocks else '0' * 64,
            'event_type': event_type,
            'details': details,
        }
        block = {**core, 'hash': hash_block(core)}
        self.blocks.append(block)
        return block

    def verify(self):
        previous = '0' * 64
        for index, block in enumerate(self.blocks):
            core = {key: value for key, value in block.items() if key != 'hash'}
            if block['index'] != index or block['previous_hash'] != previous:
                return False
            if hash_block(core) != block['hash']:
                return False
            previous = block['hash']
        return True

    def save_jsonl(self, path):
        if not self.verify():
            raise ValueError('The hash chain has failed integrity checks.')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse overwriting an existing chain to avoid accidental loss of evidence.
        with path.open('x', encoding='utf-8') as fp:
            for block in self.blocks:
                fp.write(canonical(block) + '\n')
        return path

    @classmethod
    def load_jsonl(cls, path):
        ledger = cls()
        with Path(path).open(encoding='utf-8') as fp:
            ledger.blocks = [json.loads(line) for line in fp if line.strip()]
        if not ledger.verify():
            raise ValueError('Ledger integrity verification failed.')
        return ledger
