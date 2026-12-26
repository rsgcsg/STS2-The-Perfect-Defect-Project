"""The research game, independent of a particular adapter or model.

This is the observed Mac build. A port needs its own game evidence. Loading
a historical recording or inspecting a different game is not a new run.
"""
from . import Host, restore_host

GAME = dict(platform="darwin", machine="arm64", game_version="v0.111.0",
            game_sha256="9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4",
            sts2_mvid="57785517-0b16-42b9-8b36-bad6fb28384b",
            source_pack_sha256="b3c9f133143f98a1c329c3d2efc7d8a9feb395db46fd3965b899487bf1f4d106")
BASELINE = "normal-sp-all-unlocked-v1"
PROGRESS = "cb143150c43eee3ffde50e5ce8e7142bb16138cd699a65d02277b1c3a93619cd"
DIRECT = "p1v3-direct-2"


def research_game(identity):
    for key, expected in GAME.items():
        if identity.get(key) != expected:
            raise ValueError(f"research requires {GAME['game_version']} on Mac ARM64, check {key}")
    if identity["kind"] != "host":
        raise ValueError("a research adapter is required")
    adapter = identity["adapter"]
    if adapter["direct_input"] != DIRECT or adapter["direct_baseline"] != BASELINE:
        raise ValueError("incompatible research adapter or progress baseline")
    return dict(GAME, baseline=BASELINE, progress_sha256=PROGRESS, direct_input=DIRECT)


def research_host(library, name, destination, *, expected_sha256=None, vocab_digest=None) -> Host:
    host = restore_host(library, name, destination, expected_sha256=expected_sha256,
                        game_sha256=GAME["game_sha256"], vocab_digest=vocab_digest)
    research_game(host.identity)
    return host
