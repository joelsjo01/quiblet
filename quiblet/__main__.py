import argparse
import json

from .cases import prepare, write_json, read_json


def main():
    parser = argparse.ArgumentParser(description="Quiblet local development investigations")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", default="configs/dynabench.json")
    prep.add_argument("--data", default="data/cache/dynabench")
    prep.add_argument("--data-only", action="store_true")
    prefix_prep = commands.add_parser("prefix-prepare")
    prefix_prep.add_argument("--config", default="configs/prefix_cache.json")
    prefix_prep.add_argument("--data", default="data/cache/prefix-cache")
    prefix_run = commands.add_parser("prefix-study")
    prefix_run.add_argument("--data", default="data/cache/prefix-cache")
    prefix_run.add_argument("--output", required=True)
    prefix_run.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    build = commands.add_parser("contrast-build")
    build.add_argument("--data", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    build.add_argument("--transfer-model")
    build.add_argument("--healthy", action="store_true")
    contrast = commands.add_parser("contrast-compare")
    contrast.add_argument("--input", required=True)
    contrast.add_argument("--output", required=True)
    live = commands.add_parser("contrast-live")
    live.add_argument("--data", required=True)
    live.add_argument("--study", required=True)
    live.add_argument("--input", required=True)
    live.add_argument("--method", required=True)
    live.add_argument("--output", required=True)
    live.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    for name in ("compare", "check", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--data", default="data/cache/dynabench")
        command.add_argument("--device", choices=("cpu", "mps"), default="cpu")
        command.add_argument("--output", required=True)
        if name == "compare":
            command.add_argument("--healthy", action="store_true")
            command.add_argument("--strategies", nargs="+")
        else:
            command.add_argument("--input", required=True)
        if name == "replay":
            command.add_argument("--method", default="block_search")
    args = parser.parse_args()
    if args.command in {"prefix-prepare", "prefix-study"}:
        from . import prefix_case
        if args.command == "prefix-prepare":
            result = prefix_case.prepare(args.config, args.data)
            print(json.dumps({"data": args.data, "artifacts": len(result["acquisition"])}, indent=2))
        else:
            prefix_case.run(args.data, args.output, device=args.device)
    elif args.command == "prepare":
        config = read_json(args.config)
        if "reuse_case" in config:
            if args.data_only:
                parser.error("Update preparation reuses data and acquires the declared checkpoint; omit --data-only")
            from .update_case import prepare_update
            result = prepare_update(args.config, args.data)
        elif config.get("target_backend") == "clip":
            from .vision import prepare_vision
            result = prepare_vision(args.config, args.data, data_only=args.data_only)
        elif config["dataset"].get("kind") == "hatecheck":
            from .hatecheck import prepare_hatecheck
            result = prepare_hatecheck(args.config, args.data)
        else:
            result = prepare(args.config, args.data, data_only=args.data_only)
        print(json.dumps(result["split_audit"], indent=2))
    elif args.command.startswith("contrast-"):
        from . import contrast
        if args.command == "contrast-build":
            contrast.build(args.data, args.output, device=args.device, transfer_model=args.transfer_model, healthy=args.healthy)
        elif args.command == "contrast-compare":
            contrast.compare(args.input, args.output)
        else:
            contrast.live(args.data, args.study, args.input, args.method, args.output, device=args.device)
    else:
        from .runner import check, compare, replay
        if args.command == "compare":
            compare(args.data, args.output, device=args.device, healthy=args.healthy, strategies=args.strategies)
        elif args.command == "check":
            check(args.data, args.input, args.output, device=args.device)
        else:
            result = replay(args.data, args.input, device=args.device, method=args.method)
            write_json(args.output, result)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
