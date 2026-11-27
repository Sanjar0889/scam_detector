import argparse
import json
import sys

def main():
    parser = argparse.ArgumentParser(description="Prepare, train and run Divergence Meter.")
    parser.add_argument("--mode", required=True, choices=("prepare", "train", "evaluate", "predict", "all"))
    parser.add_argument("--text", help="Message to classify in predict mode.")
    parser.add_argument("--split", choices=("scenario",), default="scenario",
                        help="Hold out whole generator scenarios (default).")
    args = parser.parse_args()
    if args.mode == "predict":
        if args.text is None:
            parser.error("--mode predict requires --text.")
        from src.inference import predict

        print(json.dumps(predict(args.text), ensure_ascii=False, indent=2))
        return
    if args.text is not None:
        parser.error("--text is only used in predict mode.")

    from src.dataset import load_dataset, prepare_dataset, split_dataset

    dataset = prepare_dataset() if args.mode in ("prepare", "all") else load_dataset()
    splits = split_dataset(dataset)
    print(
        f"{splits.policy} | {len(dataset)} accepted messages | train {len(splits.train)}, "
        f"validation {len(splits.validation)}, test {len(splits.test)}", flush=True,
    )
    if args.mode == "prepare":
        return

    from src.train import evaluate_all, train_all

    if args.mode in ("train", "all"):
        train_all(splits)
    if args.mode in ("evaluate", "all"):
        evaluate_all(splits)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
