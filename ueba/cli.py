import argparse

from .collector import collect


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ueba", description="UEBA anomaly detection prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="verify that Security log event 4688 collection works")

    p_collect = sub.add_parser("collect", help="collect host telemetry into the database")
    p_collect.add_argument("--db", default="data/ueba.db")
    p_collect.add_argument("--interval", type=int, default=60)
    p_collect.add_argument("--tick", type=float, default=2.0, help="process polling period")
    p_collect.add_argument("--limit", type=int, default=None, help="stop after N samples")

    p_train = sub.add_parser("train", help="train the autoencoder on collected data")
    p_train.add_argument("--db", default="data/ueba.db")
    p_train.add_argument("--out", default="models/ae.pt")
    p_train.add_argument("--percentile", type=float, default=99.5)
    p_train.add_argument("--epochs", type=int, default=300)
    p_train.add_argument("--hours", type=float, default=None,
                         help="use only the first N hours of collection as training data")
    p_train.add_argument("--exclude-labels", default=None,
                         help="labels JSON whose intervals must be kept out of training")

    p_detect = sub.add_parser("detect", help="analyse live activity with a saved model")
    p_detect.add_argument("--db", default="data/ueba.db")
    p_detect.add_argument("--model", default="models/ae.pt")
    p_detect.add_argument("--interval", type=int, default=60)
    p_detect.add_argument("--tick", type=float, default=2.0, help="process polling period")
    p_detect.add_argument("--limit", type=int, default=None)

    p_report = sub.add_parser("report", help="render an HTML report of detected anomalies")
    p_report.add_argument("--db", default="data/ueba.db")
    p_report.add_argument("--model", default="models/ae.pt")
    p_report.add_argument("--out", default="reports/report.html")
    p_report.add_argument("--labels", default="reports/labels.json")

    p_sim = sub.add_parser("simulate", help="run a safe local anomaly scenario")
    p_sim.add_argument("--scenario", required=True)

    args = parser.parse_args(argv)

    if args.command == "check":
        from .winlog import check

        ok, message = check()
        print(message)
        raise SystemExit(0 if ok else 1)
    elif args.command == "collect":
        collect(args.db, interval=args.interval, tick=args.tick, limit=args.limit)
    elif args.command == "train":
        from .model import train

        exclude = None
        if args.exclude_labels:
            import json

            from .report import LABEL_TAIL_SECONDS

            with open(args.exclude_labels, encoding="utf-8") as fh:
                exclude = [(item["t_start"], item["t_end"] + LABEL_TAIL_SECONDS)
                           for item in json.load(fh)]
        train(args.db, args.out, percentile=args.percentile, epochs=args.epochs,
              hours=args.hours, exclude=exclude)
    elif args.command == "detect":
        from .detect import detect

        detect(args.db, args.model, interval=args.interval, tick=args.tick, limit=args.limit)
    elif args.command == "report":
        from .report import build_report

        build_report(args.db, args.model, args.out, labels_path=args.labels)
    elif args.command == "simulate":
        import os
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        import attack_sim

        attack_sim.run(args.scenario)


if __name__ == "__main__":
    main()
