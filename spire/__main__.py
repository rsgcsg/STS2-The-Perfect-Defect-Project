"""Local Agent entry. JSON on stdout, nonzero on failure."""
import argparse
import json
import sys
from pathlib import Path

from .library import Library


def _interact(library, out, **options):
    """JSON lines. Only an explicit command tied to this view can make a move."""
    from .exchange import exchange
    with exchange(library, out, **options) as session:
        view = session.view()
        while view["status"] == "paused":
            print(json.dumps(view, ensure_ascii=False, allow_nan=False), flush=True)
            try:
                line = sys.stdin.readline()
            except KeyboardInterrupt:
                break
            if not line:
                break
            request = json.loads(line)
            if request == {"stop": True}:
                break
            if not isinstance(request, dict):
                raise ValueError("expected a decision object")
            if request.keys() == {"token", "index"}:
                view = session.choose(request["token"], request["index"])
            elif request.keys() == {"token", "steps"}:
                view = session.run(request["token"], request["steps"])
            else:
                raise ValueError("expected token and either index or steps")
    return session.receipt


def _sampling(args):
    from .direct import Sampling
    values = dict(save_share=args.save_share, problem_share=args.problem_share,
                  act_weights=tuple(args.acts) if args.acts is not None else None,
                  act_floor=args.act_floor, problem_mode=args.problem_mode,
                  uses=args.uses, capacity=args.capacity)
    active = {k: v for k, v in values.items() if v is not None}
    if args.episodes is None:
        if active:
            raise ValueError("set --episodes and --save-share to change the native starting pool")
        return None
    if args.save_share is None:
        raise ValueError("provide --save-share, use 0 for fresh games only")
    if args.command == "train" and not args.save_share and len(active) > 1:
        raise ValueError("save sampling options are inactive when --save-share is 0")
    return Sampling(args.episodes, **active)


def run(args: argparse.Namespace) -> dict:
    if args.command == "review-client":
        from .records.client import client_cases
        package = args.package
        if package is None:
            candidates = list((args.window / "package").glob("*/receipt.json"))
            if len(candidates) != 1:
                raise ValueError("supply --package for a live window or restore one archived client recording")
            package = candidates[0].parent
        if not args.verify_player:
            return client_cases(args.window, package, turn=args.turn, result=args.result)
        import torch
        from .client_player import verify_player
        torch.set_num_threads(1)
        result = client_cases(args.window, package, result=args.result)
        result["player_check"] = verify_player(Library(args.library), result)
        if args.turn is not None:
            if not 1 <= args.turn <= result["turns"]:
                raise ValueError("turn outside recorded client offers")
            result["cases"] = [result["cases"][args.turn - 1]]
        return result
    library = Library(args.library, create=args.command == "retain")
    if args.command == "list":
        entries = []
        for name in library.names():
            ref = library.read(name)
            entries.append(dict(name=name, sha256=ref["sha256"], metadata=ref["set"]["metadata"]))
        return dict(ok=True, items=entries)
    if args.command == "copy":
        ref = library.copy_to(args.name, args.destination, expected_sha256=args.pin)
        return dict(ok=True, name=ref["name"], sha256=ref["sha256"], files=len(ref["set"]["files"]))
    if args.command == "restore":
        if not args.name.startswith(("step/", "client/", "exchange/")):
            raise ValueError("restore a step/, exchange/ or client/ archive")
        library.restore(args.name, args.out, expected_sha256=args.pin)
        return dict(ok=True, name=args.name, sha256=args.pin, directory=str(args.out))
    if args.command == "trace":
        from .origins import trace
        return trace(library, args.report, args.seed, args.weights, args.report_pin)
    if args.command == "rebuild-host":
        from .games.rebuild import rebuild
        return rebuild(library, args.source, args.out, pin=args.pin)
    if args.command == "inspect":
        if args.client_pin and not args.client:
            raise ValueError("--client-pin requires --client")
        from .games import inspect_game, require_same_game
        identity = inspect_game(library, args.name, expected_sha256=args.pin)
        result = dict(ok=True, identity=identity)
        if args.research:
            from .games.target import research_game
            result["research"] = research_game(identity)
        if args.client:
            result["client"] = inspect_game(library, args.client, expected_sha256=args.client_pin)
            require_same_game(identity, result["client"])
        return result
    if args.command in ("play", "learn", "review", "starts", "train", "paired", "review-paired", "status", "retain", "batch", "reproduce"):
        import torch
        torch.set_num_threads(1)
    if args.command == "retain":
        from .archive import retain_client, retain_exchange, retain_player, retain_step
        if args.name.startswith("player/"):
            if args.package is not None or args.trained is not None:
                raise ValueError("select the player using the training directory only")
            record = retain_player(library, args.name, args.directory, checkpoint_pin=args.checkpoint_pin)
        elif args.checkpoint_pin is not None:
            raise ValueError("--checkpoint-pin is for player/<name>")
        elif args.name.startswith("exchange/"):
            if args.package is not None:
                raise ValueError("exchange retention takes no client package")
            record = retain_exchange(library, args.name, args.directory, trained=args.trained)
        elif args.trained is not None:
            raise ValueError("--trained is for an exchange recording")
        elif args.package is not None:
            record = retain_client(library, args.name, args.directory, args.package)
        else:
            record = retain_step(library, args.name, args.directory)
        return dict(ok=True, name=record["name"], sha256=record["sha256"],
                    files=len(record["set"]["files"]), metadata=record["set"]["metadata"])
    if args.command == "status":
        from .learning.status import status
        return status(library, args.run)
    if args.command == "train":
        from .learning.online import train
        from .learning.objective import Loss
        selected = {k: v for k, v in vars(args).items()
                    if k in Loss.__dataclass_fields__ and v is not None}
        loss = Loss(**selected) if selected else None
        from .learning.schedule import Schedule
        rates = (args.actor_lr, args.critic_lr, args.warmup_steps, args.ema_decay)
        schedule = None
        if any(x is not None for x in rates):
            if None in rates:
                raise ValueError("set --actor-lr --critic-lr --warmup-steps --ema-decay together")
            schedule = Schedule(*rates)
        pipeline = None
        if args.pipeline:
            from .learning.pipeline import settings
            pipeline = settings(**{k: v for k, v in vars(args).items()
                                   if k in ("clip", "clip_high", "target_kl") and v is not None})
        elif any(x is not None for x in (args.clip, args.clip_high, args.target_kl)):
            raise ValueError("clipping and KL options require --pipeline")
        return train(library, args.out, host=args.host, seeds=args.seed, source=args.source,
                     scratch_vocab=args.scratch_vocab, pin=args.source_pin, host_pin=args.host_pin,
                     resume=args.resume, checkpoint_pin=args.checkpoint_pin, retention=args.retention,
                     rng_seed=args.rng_seed, parallel=args.parallel, prefix_pages=args.prefix_pages,
                     carry=args.carry, schedule=schedule, learners=args.learners, pipeline=pipeline,
                     learner_device=args.learner_device, loss=loss,
                     gateway=args.gateway, sampling=_sampling(args))
    if args.command == "review-paired":
        from .paired import review_paired
        result = review_paired(library, args.run, from_trained=args.from_trained, trained=args.trained)
        if args.history:
            from .records.exposure import training_overlap
            result["training_overlap"] = training_overlap(result["plan"], args.history)
        return result
    if args.command == "paired":
        from .paired import paired
        from .selection import LocalPlayer, Player
        left = args.from_trained
        if left is None:
            if args.from_checkpoint_pin or not args.weights:
                raise ValueError("select --weights with --source")
            left = Player(args.source, args.weights, args.source_pin)
        else:
            if args.source_pin is not None:
                raise ValueError("use --from-checkpoint-pin with --from-trained")
            left = LocalPlayer(left, args.weights or "raw")
        right = args.trained
        if right is None:
            if args.checkpoint_pin or not (args.alt_weights or args.weights):
                raise ValueError("select retained --alt-weights")
            right = Player(args.alternative, args.alt_weights or args.weights, args.alt_pin)
        else:
            if args.alt_pin is not None:
                raise ValueError("use --checkpoint-pin with --trained")
            right = LocalPlayer(right, args.alt_weights or "raw")
        return paired(library, args.out, source=left, alternative=right, host=args.host,
                      host_pin=args.host_pin, seeds=args.seed, budget=args.budget, limit=args.limit,
                      source_checkpoint_pin=args.from_checkpoint_pin, checkpoint_pin=args.checkpoint_pin)
    if args.command == "review":
        trained = args.trained
        if args.weights is not None:
            from .selection import LocalPlayer
            if trained is None:
                raise ValueError("--weights requires --trained for review")
            trained = LocalPlayer(trained, args.weights)
        if args.step is not None and not args.cases:
            raise ValueError("--step requires --cases")
        if args.cases and not args.exchange:
            raise ValueError("--cases requires --exchange")
        if args.exchange:
            if args.repeat:
                raise ValueError("--repeat is for single-player recordings")
            if args.cases:
                from .exchange import exchange_cases
                return exchange_cases(library, args.run, trained=trained, step=args.step)
            from .exchange import review_exchange
            return review_exchange(library, args.run, trained=trained)
        from .research import review
        return review(library, args.run, trained, args.repeat)
    if args.command == "starts":
        from .play import probe_starts
        from .selection import Player
        sampling = _sampling(args)
        return probe_starts(library, args.out, player=Player(args.source, args.weights, args.source_pin),
                            host=args.host, seed=args.seed, budget=args.budget, sampling=sampling,
                            host_pin=args.host_pin)
    if args.command == "play":
        from .play import play
        from .selection import LocalPlayer, Player
        if args.trained is not None:
            if args.source_pin is not None:
                raise ValueError("use --checkpoint-pin with --trained")
            player = LocalPlayer(args.trained, args.weights or "raw")
        else:
            if args.checkpoint_pin or not args.weights:
                raise ValueError("use --weights and optionally --source-pin with --source")
            player = Player(args.source, args.weights, args.source_pin)
        if args.limit is not None and args.budget:
            raise ValueError("choose a limit or a scored budget")
        driver = _interact if args.exchange else play
        return driver(library, args.out, player=player, host=args.host, host_pin=args.host_pin,
                      seed=args.seed, budget=args.budget, limit=4096 if args.limit is None else args.limit,
                      checkpoint_pin=args.checkpoint_pin)
    if args.command == "reproduce":
        from .learning.reproduce import reproduce, reproduce_group
        if args.step:
            if args.name:
                raise ValueError("choose a recorded trial or a local gateway step")
            return reproduce_group(library, args.step, parent=args.parent, pin=args.pin)
        if not args.name or args.parent:
            raise ValueError("provide a trial name, or --step with its parent when needed")
        pin = library.read(args.name, expected_sha256=args.pin)["sha256"]
        return dict(ok=True, **reproduce(library, args.name, expected_sha256=pin))
    if args.command == "batch":
        from .learning.feed import read_batch
        pin = library.read(args.name, expected_sha256=args.pin)["sha256"]
        batch = read_batch(library, args.name, expected_sha256=pin, retention=args.retention,
                           start=args.start, stop=args.stop)
        return dict(ok=True, **batch.summary())
    if args.command == "learn":
        from .learning import update
        pin = library.read(args.name, expected_sha256=args.pin)["sha256"]
        return dict(ok=True, **update(library, args.name, args.out, expected_sha256=pin,
                                     retention=args.retention, resume=args.resume))
    from .research import study
    from .selection import LocalPlayer, Player
    if args.source_pin and not args.source:
        raise ValueError("--source-pin requires --source")

    alternative = args.trained
    if args.alternative is not None:
        alternative = Player(args.alternative, args.alt_weights or args.weights, args.alt_pin)
    elif args.trained is not None:
        if args.alt_pin is not None:
            raise ValueError("use --checkpoint-pin with --trained")
        alternative = LocalPlayer(args.trained, args.alt_weights or "raw")
    elif args.alt_weights or args.alt_pin is not None:
        raise ValueError("select --alternative or --trained before specifying alternative weights")
    return study(library, args.report, args.seed, Player(args.source, args.weights, args.source_pin),
                 report_pin=args.report_pin, alternative=alternative, checkpoint_pin=args.checkpoint_pin)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m spire")
    parser.add_argument("--library", type=Path,
                        default=Path.home() / ".local/share/spireagent/retained")
    cmd = parser.add_subparsers(required=True, dest="command")
    cmd.add_parser("list", help="read saved manifests only")
    client = cmd.add_parser("review-client", help="read actual client choices without launching the game")
    client.add_argument("window", type=Path)
    client.add_argument("--package", type=Path, help="required for original windows")
    client.add_argument("--result", type=Path)
    client.add_argument("--verify-player", action="store_true", help="recompute the recorded first combat choice")
    client.add_argument("--turn", type=int, help="inspect one turn, starting at 1")
    replay = cmd.add_parser("review-paired", help="recompute a development panel from its original games")
    replay.add_argument("run", type=Path)
    replay.add_argument("--from-trained", type=Path)
    replay.add_argument("--trained", type=Path)
    replay.add_argument("--history", nargs="+", type=Path,
                        help="check exact seed overlap with these local training runs or steps")
    inspect = cmd.add_parser("inspect", help="verify retained game files, optionally match a client")
    inspect.add_argument("name")
    inspect.add_argument("--pin")
    inspect.add_argument("--research", action="store_true",
                         help="check the retained build against the research game before launch")
    inspect.add_argument("--client")
    inspect.add_argument("--client-pin")
    build = cmd.add_parser("rebuild-host", help="compile a trusted source set and verify all host products")
    build.add_argument("source", help="source/<name> in the private library")
    build.add_argument("out", type=Path, help="new private build directory")
    build.add_argument("--pin", required=True, help="trusted source set SHA256, required before running MSBuild")
    retain = cmd.add_parser("retain", help="archive one player, training step, exchange or client recording to a private library")
    retain.add_argument("name", help="new player/<name>, step/<name>, exchange/<name> or client/<name>")
    retain.add_argument("directory", type=Path)
    retain.add_argument("--checkpoint-pin", help="expected checkpoint SHA256 for player/<name>")
    retain.add_argument("--trained", type=Path, help="original local player for an exchange recording")
    retain.add_argument("--package", type=Path, help="original package for a client recording")
    copy = cmd.add_parser("copy", help="copy one pinned set into another private library")
    copy.add_argument("name")
    copy.add_argument("destination", type=Path)
    copy.add_argument("--pin", required=True, help="SHA256 of the selected set")
    restore = cmd.add_parser("restore", help="retrieve a training step, exchange or client recording")
    restore.add_argument("name")
    restore.add_argument("out", type=Path)
    restore.add_argument("--pin", required=True, help="SHA256 of the selected set")
    status = cmd.add_parser("status", help="inspect a local training run before continuing")
    status.add_argument("run", type=Path)
    train = cmd.add_parser("train", help="one local actor-critic update per group of fresh games")
    train.add_argument("--gateway", action="store_true", default=None,
                       help="collect complete groups via the native DHR1 gateway and shared memory")
    train.add_argument("--pipeline", action="store_true",
                       help="collect one native group ahead and gate PPO updates by global KL")
    train.add_argument("--clip", type=float, help="lower PPO width (default 0.2)")
    train.add_argument("--clip-high", type=float, help="upper PPO width (default 0.26)")
    train.add_argument("--target-kl", type=float, help="stop before any update above this KL (default 0.03)")
    train.add_argument("--learner-device", choices=("cpu", "mps", "cuda:0", "cuda"),
                       help="cpu by default, single mps or cuda:0, or cuda with one visible device per worker")
    train.add_argument("--learners", type=int,
                       help="local gradient workers per native group, default 1, inherited on resume")
    train.add_argument("--parallel", type=int, help="games per update, inherited on resume")
    train.add_argument("--prefix-pages", type=int, help="update on the first N 32-row pages per game")
    pair = cmd.add_parser("paired", help="play both sides on the same development seeds")
    for task in (train, pair):
        task.add_argument("out", type=Path)
        task.add_argument("--host", required=True)
        task.add_argument("--host-pin")
        task.add_argument("--seed", nargs="+", required=True)
        task.add_argument("--source-pin")
        task.add_argument("--checkpoint-pin")
    start = train.add_mutually_exclusive_group(required=True)
    start.add_argument("--source", help="new run from raw weights with a new optimizer")
    start.add_argument("--scratch-vocab", help="new random player using only this set's vocabulary")
    start.add_argument("--resume", type=Path, help="continue a completed local training step")
    start.add_argument("--carry", help="import RL6 learner and successful-step count, requires --rng-seed --gateway --parallel N (N >= 2), N seeds per group")
    losses = train.add_argument_group("joint loss for new --gateway runs from raw weights or scratch")
    losses.add_argument("--value-coef", type=float, help="outcome prediction on every row")
    losses.add_argument("--terminal-coef", type=float, help="additional outcome prediction on terminal rows")
    losses.add_argument("--hp-coef", type=float, help="auxiliary HP prediction on valid labels")
    losses.add_argument("--entropy-coef", type=float, help="normalized entropy on multi-choice rows")
    losses.add_argument("--noncombat-log-barrier-coef", type=float, help="log barrier outside combat")
    train.add_argument("--actor-lr", type=float, help="new --gateway runs only, set all four schedule options for joint clip and EMA")
    train.add_argument("--critic-lr", type=float, help="constant head rate")
    train.add_argument("--warmup-steps", type=int, help="actor warmup in successful updates")
    train.add_argument("--ema-decay", type=float, help="upper bound on warm-started EMA decay")
    train.add_argument("--retention", type=float)
    train.add_argument("--rng-seed", type=int)
    left = pair.add_mutually_exclusive_group(required=True)
    left.add_argument("--source")
    left.add_argument("--from-trained", type=Path)
    right = pair.add_mutually_exclusive_group(required=True)
    right.add_argument("--alternative")
    right.add_argument("--trained", type=Path)
    pair.add_argument("--from-checkpoint-pin")
    pair.add_argument("--weights", choices=["raw", "ema"])
    pair.add_argument("--alt-weights", choices=["raw", "ema"])
    pair.add_argument("--alt-pin")
    pair.add_argument("--budget", type=int, default=0)
    pair.add_argument("--limit", type=int)
    starts = cmd.add_parser("starts", help="check actual native starts without learning")
    starts.add_argument("out", type=Path)
    starts.add_argument("--host", required=True)
    starts.add_argument("--host-pin")
    starts.add_argument("--seed", required=True)
    starts.add_argument("--source", required=True)
    starts.add_argument("--source-pin")
    starts.add_argument("--weights", choices=["raw", "ema"], required=True)
    starts.add_argument("--budget", type=int, default=8192)
    for task in (starts, train):
        task.add_argument("--episodes", type=int, required=task is starts, help="games per worker per group")
        task.add_argument("--save-share", type=float, required=task is starts)
        task.add_argument("--problem-share", type=float)
        task.add_argument("--acts", type=float, nargs=3)
        task.add_argument("--act-floor", type=float)
        task.add_argument("--problem-mode", choices=["natural", "target"])
        task.add_argument("--uses", type=int)
        task.add_argument("--capacity", type=int)
    play = cmd.add_parser("play", help="run one Defect A0 research game in a fresh directory")
    play.add_argument("--exchange", action="store_true", help="pause for JSON commands at decisions")
    play.add_argument("out", type=Path)
    play.add_argument("--host", required=True)
    play.add_argument("--host-pin")
    play.add_argument("--seed", required=True)
    models = play.add_mutually_exclusive_group(required=True)
    models.add_argument("--source")
    models.add_argument("--trained", type=Path)
    play.add_argument("--weights", choices=["raw", "ema"])
    play.add_argument("--source-pin")
    play.add_argument("--checkpoint-pin")
    play.add_argument("--budget", type=int, default=0, help="visible clock; exhaustion is a loss")
    play.add_argument("--limit", type=int, help="unscored safety cutoff (default 4096)")
    review = cmd.add_parser("review", help="verify completed play and recompute each choice")
    review.add_argument("--exchange", action="store_true", help="read a development handoff")
    review.add_argument("--cases", action="store_true", help="read the actual exchange actions and successors")
    review.add_argument("--step", type=int, help="one zero-based exchange step with --cases")
    review.add_argument("run", type=Path)
    review.add_argument("--repeat", type=Path, help="compare another recorded run of the same player and seed")
    review.add_argument("--trained", type=Path, help="original local training step")
    review.add_argument("--weights", choices=["raw", "ema"], help="require the recorded local weight selection")
    replay = cmd.add_parser("reproduce", help="measure drift after replaying a recorded CPU update")
    replay.add_argument("name", nargs="?")
    replay.add_argument("--step", type=Path, help="local sealed gateway step, --pin pins its checkpoint")
    replay.add_argument("--parent", type=Path, help="preceding local step for a continued update")
    replay.add_argument("--pin")
    batch = cmd.add_parser("batch", help="verify behavior and targets on recorded native chunks")
    batch.add_argument("name")
    batch.add_argument("--pin")
    batch.add_argument("--start", type=int, default=0, help="first producer chunk, zero-based")
    batch.add_argument("--stop", type=int, help="exclusive end in chunks")
    batch.add_argument("--retention", type=float, required=True)
    learn = cmd.add_parser("learn", help="one local policy head step on a retained native training sample")
    learn.add_argument("name")
    learn.add_argument("out", type=Path)
    learn.add_argument("--pin")
    learn.add_argument("--retention", type=float, default=.995)
    learn.add_argument("--resume", type=Path)
    trace = cmd.add_parser("trace", help="locate recorded inputs and named training starts")
    trace.add_argument("report")
    trace.add_argument("--seed", required=True)
    trace.add_argument("--weights", choices=["raw", "ema"], required=True)
    trace.add_argument("--report-pin")
    check = cmd.add_parser("study", help="recompute decisions on recorded public inputs")
    check.add_argument("report")
    check.add_argument("--seed", required=True)
    check.add_argument("--source", default="", help="omit for a unique content match")
    check.add_argument("--weights", choices=["raw", "ema"], required=True)
    alternatives = check.add_mutually_exclusive_group()
    alternatives.add_argument("--alternative", help="retained player name")
    alternatives.add_argument("--trained", type=Path, help="compare a local training directory (default raw)")
    check.add_argument("--checkpoint-pin", help="expected SHA256 of the --trained checkpoint")
    check.add_argument("--alt-weights", choices=["raw", "ema"])
    for opt in ("source", "report", "alt"):
        check.add_argument(f"--{opt}-pin", help="expected SHA256 of the saved set")
    args = parser.parse_args()
    try:
        result = run(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__, detail=str(exc))))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
