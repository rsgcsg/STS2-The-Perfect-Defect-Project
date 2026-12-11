# Synthetic DHR1 fixed frame

`fixed-combat-frame.b64` is a base64 P1v3 combat frame (4,898 bytes, SHA-256
`52402ed4624db04ae2dcc505dd9000f8f0aa9f940a3444eaeb249dde311fc308`).

It was generated from the public contract fixture `combat_observation()` in
`python/tests/test_p1_v3_contract.py` with the frozen vocabulary
`components/direct-host/fixtures/p1v3_vocab_v1.json` via
`stpd.p1.v3.encode.encode_observation`.  It contains no game asset, model
weight, Human row or site information.  The closed-loop tests and the local
transport benchmark use the same bytes so a frame-size or vocabulary change is
visible in one place.
