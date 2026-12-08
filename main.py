import argparse
import json

from src import config


def main():
    parser = argparse.ArgumentParser(description="SMS scam detection experiments")
    parser.add_argument("--mode", required=True, choices=("prepare", "train", "evaluate", "predict", "export", "all"))
    parser.add_argument("--model", choices=list(config.MODELS), help="Train only this model; default: all five")
    parser.add_argument("--text")
    parser.add_argument("--normalized", action="store_true", help="Input already normalized with supplied v2 normalizer")
    args = parser.parse_args()
    if args.model and args.mode != "train":
        parser.error("--model is supported only with --mode train")
    if args.mode == "predict":
        if args.text is None:
            parser.error("predict requires --text")
        from src.inference import predict
        print(json.dumps(predict(args.text, normalized=args.normalized), ensure_ascii=False, indent=2))
        return
    if args.text is not None:
        parser.error("--text requires --mode predict")
    if args.mode == "export":
        from src.inference import export_checkpoints
        export_checkpoints()
        return
    from src.dataset import prepare_dataset, load_splits
    splits = prepare_dataset() if args.mode in ("prepare", "all") else load_splits()
    print(f"Train {len(splits.train)}, validation {len(splits.validation)}, test {len(splits.test)}")
    if args.mode == "prepare":
        return
    from src.train import train_all, evaluate_all
    if args.mode in ("train", "all"):
        train_all(splits, [args.model] if args.model else None)
    if args.mode in ("evaluate", "all"):
        evaluate_all(splits)
        from src.ensemble import SPEC
        if SPEC.exists():
            from ensemble_experiment import evaluate
            evaluate(splits)


if __name__ == "__main__":
    main()
