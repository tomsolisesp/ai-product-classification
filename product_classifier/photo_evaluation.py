"""Reproduce a pre-labeled photo evaluation without fitting or threshold tuning."""
import argparse, hashlib, json, time
from pathlib import Path
from urllib.request import urlopen
from .photos import suggest, image_input, REVISION, PROMPTS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/abo-holdout/manifest.json")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default="artifacts/clip-heldout.json")
    args = parser.parse_args()
    path = Path(args.manifest); manifest = json.loads(path.read_text()); rows = []
    for item in manifest["images"]:
        if not item["included"]: continue
        image = path.parent / item["file"]
        if not image.exists() and args.download:
            image.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(item["source_url"], timeout=30) as response: image.write_bytes(response.read())
        data = image.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]: raise ValueError("Image checksum mismatch")
        start = time.perf_counter(); result = suggest(image_input(data))
        rows.append({"id": item["item_id"], "expected": item["visual_label"], **result, "elapsed_ms": (time.perf_counter()-start)*1000})
    classes = {label: {"correct": sum(r["label"]==label for r in rows if r["expected"]==label), "count": sum(r["expected"]==label for r in rows)} for label in sorted({r["expected"] for r in rows})}
    correct = sum(r["label"]==r["expected"] for r in rows)
    report = {"model_revision": REVISION, "prompts": PROMPTS, "data_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "correct": correct, "count": len(rows), "accuracy": correct/len(rows), "by_class": classes, "gate_passed": correct/len(rows)>=.8 and all(c["correct"]/c["count"]>=.5 for c in classes.values()), "limitations": "Assistant visual labels, convenience sample, related styles and unknown pretraining overlap. Always human review.", "rows": rows}
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
    if not report["gate_passed"]: raise SystemExit(1)

if __name__ == "__main__": main()
