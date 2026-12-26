import base64

# Reproduce with 7ff71aa08 tests/test_records.py setUp: decision-vocab.json and self.frame.
# One mapped combat.end_turn in a decision with no scene.
VOCAB = (
    b'{"digest":"09ee317dbc6adda357a68e9e9b8a9f843efc5b046576d39db0cb80f63abe6a0c","namespaces'
    b'":{"action":[{"id":"combat.end_turn"}],"card":[],"character":[],"companion":[],"enchant"'
    b':[],"enemy":[],"event":[],"field":[],"intent":[],"keyword":[],"node":[],"option":[],"orb'
    b'":[],"potion":[],"relic":[],"status":[]},"schema":"stpd/p1-v3-vocab-1","version":1}'
)
FRAME = base64.b64decode(
    b'UDFWMwEAsAAeAAEA+uiB2M1Lf3lyzar2U5udUgnuMX28at2jpKq7ETeDHta8fXJImL7hfNoXmM89eTjcp+Vl4kHu'
    b'ViXgxxoqyoNbsrxRPmo5tvPSiVZTJ2csscpup5uH9mAvolAAAAAAAQAALkKO9gAAAAAAAAAAAAAAAAAAAAAAAAAA'
    b'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAEAAAADABAAAAABAAEBAAAAAAAAAAAAAAAAAAAAAAAA'
    b'AAABAAAAAAAEAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAgAAAAQAAAAJC5zdGF0dXNkZWNpc2lvbg=='
)
