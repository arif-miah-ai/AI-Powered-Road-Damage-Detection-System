import csv
import hashlib
import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class ArtifactTests(unittest.TestCase):
    def test_model_hash(self):
        metadata=json.loads((ROOT/"model_metadata.json").read_text())
        self.assertEqual(hashlib.sha256((ROOT/"models/best.pt").read_bytes()).hexdigest(),metadata["sha256"])
        self.assertEqual(metadata,json.loads((ROOT/"models/model_metadata.json").read_text()))

    def test_split_manifest(self):
        path=ROOT/"results/split_manifest.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),(ROOT/"results/manifest_sha256.txt").read_text().strip())
        with path.open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),len({r["sha256"] for r in rows}))
        with (ROOT/"results/split_statistics.csv").open() as f:
            stats=list(csv.DictReader(f))
        self.assertEqual(sum(int(r["images"]) for r in stats),len(rows))
        for s in stats:
            self.assertEqual(sum(r["split"]==s["split"] for r in rows),int(s["images"]))
        metrics=json.loads((ROOT/"results/metrics.json").read_text())
        self.assertEqual(sum(r["split"]=="test" for r in rows),metrics["planned_test_images"])

    def test_classes(self):
        classes=json.loads((ROOT/"configs/classes.json").read_text())["names"]
        self.assertEqual(classes,json.loads((ROOT/"model_metadata.json").read_text())["classes"])

    def test_validation_metrics(self):
        with (ROOT/"results/train_results.csv").open() as f:
            history=list(csv.DictReader(f))
        val=json.loads((ROOT/"results/validation_metrics.json").read_text())
        meta=json.loads((ROOT/"model_metadata.json").read_text())
        self.assertEqual(len(history),meta["epochs_completed"])
        best=max(history,key=lambda r:float(r["metrics/mAP50-95(B)"]))
        self.assertEqual(int(best["epoch"]),val["epoch"])
        for k in ["precision","recall","mAP50"]:
            self.assertEqual(val[k],float(best[f"metrics/{k}(B)"]))
        self.assertEqual(val["mAP50_95"],float(best["metrics/mAP50-95(B)"]))

    def test_pending_test_not_claimed(self):
        test=json.loads((ROOT/"results/metrics.json").read_text())
        self.assertEqual(test["status"],"pending")
        self.assertEqual(test["test_images"],0)
        for k in ["precision","recall","mAP50","mAP50_95"]:
            self.assertIsNone(test[k])
