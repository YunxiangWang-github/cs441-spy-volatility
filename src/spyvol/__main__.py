"""Explicit CLI stages; validation never evaluates the held-out test period."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .data import parse_chart
from .experiment import evaluate, load_json, prepare, save_json, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    download_parser = sub.add_parser("download", help="Download raw daily SPY observations")
    download_parser.add_argument("--config", default="config.json")
    download_parser.add_argument("--output", default="data/source")
    prepare_parser = sub.add_parser("prepare", help="Build purged, labeled temporal partitions")
    prepare_parser.add_argument("--config", default="config.json")
    prepare_parser.add_argument("--source", default="data/source/spy_yahoo_chart.json")
    prepare_parser.add_argument("--receipt", default="data/source/download_receipt.json")
    prepare_parser.add_argument("--output", default="data/prepared")
    for stage in ["validate", "final-test"]:
        p = sub.add_parser(stage, help="Select on validation" if stage == "validate" else
                           "Evaluate frozen models on final test ONCE")
        p.add_argument("--dataset", default="data/prepared")
        p.add_argument("--run", default="runs/validation_v1")
    args = parser.parse_args()
    if args.stage == "download":
        cfg = load_json(args.config)
        if cfg["symbol"] != "SPY":
            raise ValueError("Only SPY is supported")
        def epoch(s):
            return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())
        query = urlencode({"period1": epoch(cfg["start"]), "period2": epoch(cfg["end_exclusive"]),
                           "interval": "1d"})
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/SPY?{query}"
        output = Path(args.output)
        if output.exists():
            raise FileExistsError("Source folder already exists; keep the frozen original")
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45) as response:
            raw = response.read()
        frame = parse_chart(json.loads(raw))
        output.mkdir(parents=True)
        (output / "spy_yahoo_chart.json").write_bytes(raw)
        save_json(output / "download_receipt.json", {"url": url,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(raw).hexdigest(), "observations": len(frame),
            "source": "Yahoo Finance daily chart endpoint; raw historical SPY observations"})
        print(f"Saved {len(frame)} observations to {output}")
    elif args.stage == "prepare":
        prepare(args.source, args.receipt, args.output, load_json(args.config))
    elif args.stage == "validate":
        validate(args.dataset, args.run)
    else:
        evaluate(args.dataset, args.run)


if __name__ == "__main__":
    main()
