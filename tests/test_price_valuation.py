"""Price-valuation tests (Oussama Hamdaoui): data contract, leakage guards, metrics and the full pipeline.

Torch-free except the last class, which loads the real e0 checkpoint and is
skipped when torch/torchvision are unavailable.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from price_valuation_synthetic import FakeAgent, make_dataset, member_a_label_stats  # noqa: E402
from src.price_valuation import price_evaluate, price_regression, structural_rf, visual_integration  # noqa: E402
from src.price_valuation.data import (  # noqa: E402
    apply_group_manifest,
    assign_split,
    load_split,
    load_structural_frame,
    normalize_image_id,
)
from src.price_valuation.features import FEATURE_COLUMNS, CityEncoder, StructuralFeatureBuilder  # noqa: E402
from src.price_valuation.metrics import paired_bootstrap, regression_metrics  # noqa: E402

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision"))
E0 = os.path.join(ROOT, "checkpoints", "member_a_cnn_e0_reference_group_split_best.pth")


class TempDataMixin:
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="price_valuation_")
        cls.data = make_dataset(cls.tmp)
        cls.frame = assign_split(load_structural_frame(cls.data["csv"], cls.data["images"], verbose=False),
                                 load_split(cls.data["split"]))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class DataContractTests(TempDataMixin, unittest.TestCase):
    def test_invalid_rows_skipped_and_ids_normalized(self):
        self.assertEqual(len(self.frame), 700)  # sqft=0 row and missing-image row dropped
        self.assertEqual(normalize_image_id(42.0), "42")
        self.assertEqual(normalize_image_id("pics/42.jpg"), "42")

    def test_overlapping_split_is_refused(self):
        split = dict(self.data["split_ids"])
        split["val"] = split["val"] + [split["train"][0]]
        path = os.path.join(self.tmp, "bad_split.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(split, handle)
        with self.assertRaises(ValueError):
            load_split(path)

    def test_incomplete_split_is_refused(self):
        split = {k: list(v) for k, v in self.data["split_ids"].items()}
        split["test"] = split["test"][1:]
        frame = load_structural_frame(self.data["csv"], self.data["images"], verbose=False)
        with self.assertRaises(ValueError):
            assign_split(frame, split)

    def test_address_crossing_partitions_is_refused(self):
        split = {k: list(v) for k, v in self.data["split_ids"].items()}
        # ids 8 and 9 share one address; move only 9 to another partition
        owner = {i: n for n, ids in split.items() for i in ids}
        source, other = owner["9"], ("val" if owner["9"] != "val" else "test")
        split[source].remove("9"); split[other].append("9")
        frame = load_structural_frame(self.data["csv"], self.data["images"], verbose=False)
        with self.assertRaises(ValueError):
            assign_split(frame, split)


class GroupManifestTests(TempDataMixin, unittest.TestCase):
    def test_member_a_groups_replace_address_keys(self):
        grouped = apply_group_manifest(self.frame, self.data["split"])
        self.assertTrue(grouped["group_key"].str.startswith("grp:").all())
        self.assertEqual(grouped.loc[grouped.image_id == "8", "group_key"].item(),
                         grouped.loc[grouped.image_id == "9", "group_key"].item())


class FeatureTests(TempDataMixin, unittest.TestCase):
    def test_features_are_finite_and_complete(self):
        train = self.frame[self.frame.split == "train"]
        builder = StructuralFeatureBuilder()
        x = builder.fit_transform(train)
        self.assertEqual(list(x.columns), FEATURE_COLUMNS)
        self.assertTrue(np.isfinite(x.to_numpy()).all())
        self.assertTrue(np.isfinite(builder.transform(self.frame[self.frame.split == "test"]).to_numpy()).all())

    def test_train_location_features_are_cross_fitted(self):
        train = self.frame[self.frame.split == "train"]
        builder = StructuralFeatureBuilder()
        cross = builder.fit_transform(train)["city_log_pps"].to_numpy()
        in_sample = builder.transform(train)["city_log_pps"].to_numpy()
        self.assertFalse(np.allclose(cross, in_sample))

    def test_city_count_uses_same_scale_for_train_and_heldout(self):
        train = self.frame[self.frame.split == "train"]
        builder = StructuralFeatureBuilder()
        cross = builder.fit_transform(train)["city_log_count"].to_numpy()
        np.testing.assert_allclose(cross, builder.transform(train)["city_log_count"].to_numpy())

    def test_unseen_city_uses_global_value(self):
        train = self.frame[self.frame.split == "train"]
        encoder = CityEncoder().fit(train)
        unseen = train.head(1).assign(city="Atlantis")
        self.assertAlmostEqual(encoder.transform(unseen)["city_log_pps"].iloc[0], encoder.global_log_pps)
        self.assertEqual(encoder.transform(unseen)["city_log_count"].iloc[0], 0.0)

    def test_heldout_targets_do_not_change_heldout_features(self):
        train = self.frame[self.frame.split == "train"]
        test = self.frame[self.frame.split == "test"]
        builder = StructuralFeatureBuilder().fit(train)
        a = builder.transform(test)
        b = builder.transform(test.assign(price=test.price * 10))
        pd.testing.assert_frame_equal(a, b)


class LeakageGuardTests(TempDataMixin, unittest.TestCase):
    def test_fingerprint_verifies_matching_split(self):
        train = self.frame[self.frame.split == "train"]
        self.assertEqual(visual_integration.checkpoint_fingerprint_problems(member_a_label_stats(train), train), [])

    def test_fingerprint_rejects_different_split(self):
        train = self.frame[self.frame.split == "train"]
        stats = member_a_label_stats(train.iloc[1:])
        self.assertTrue(visual_integration.checkpoint_fingerprint_problems(stats, train))

    def test_final_checkpoint_never_scores_train_rows(self):
        rows = self.frame[self.frame.split == "train"].head(3)
        agent = FakeAgent(self.data["quality"], {})
        with self.assertRaises(ValueError):
            visual_integration.score_heldout(agent, rows, "ckpt", "sha", 8)

    def test_oof_csv_must_cover_train_only(self):
        train_ids = self.frame.loc[self.frame.split == "train", "image_id"].tolist()
        held_ids = self.frame.loc[self.frame.split != "train", "image_id"].tolist()
        row = {"fold": 0, "condition_score": 0.5, "p_low": 0.3, "p_average": 0.4, "p_high": 0.3,
               "label": "average", "confidence": 0.4, "model": "m", "checkpoint": "fold.pth"}
        path = os.path.join(self.tmp, "oof.csv")
        pd.DataFrame([{"image_id": i, **row} for i in train_ids + held_ids[:1]]).to_csv(path, index=False)
        with self.assertRaises(ValueError):
            visual_integration.load_oof_scores(path, train_ids, held_ids, "sha")
        pd.DataFrame([{"image_id": i, **row} for i in train_ids[1:]]).to_csv(path, index=False)
        with self.assertRaises(ValueError):
            visual_integration.load_oof_scores(path, train_ids, held_ids, "sha")


class MetricTests(unittest.TestCase):
    def test_regression_metrics_known_values(self):
        y = np.log([100.0, 200.0])
        p = np.log([110.0, 180.0])
        m = regression_metrics(y, p)
        self.assertAlmostEqual(m["mae"], 15.0)
        self.assertAlmostEqual(m["mape"], 0.1)
        self.assertEqual(m["within_10pct"], 1.0)

    def test_paired_bootstrap_detects_better_model(self):
        rng = np.random.default_rng(0)
        y = rng.normal(13, 0.5, 400)
        worse = y + rng.normal(0, 0.3, 400)
        better = y + rng.normal(0, 0.1, 400)
        out = paired_bootstrap(y, worse, better, n_boot=300)
        self.assertLess(out["rmse_log"]["ci95_high"], 0)
        self.assertGreater(out["mae"]["p_b_better"], 0.99)


class EndToEndTests(TempDataMixin, unittest.TestCase):
    def test_full_pipeline_finds_visual_signal_and_seals_test(self):
        out = os.path.join(self.tmp, "price_valuation")
        d = {k: os.path.join(out, k) for k in ("structural", "visual", "price_model", "evaluation")}
        common = ["--csv_path", self.data["csv"], "--images_dir", self.data["images"], "--split_file", self.data["split"]]

        rf = structural_rf.main(common + ["--output_dir", d["structural"], "--grid", "quick",
                                          "--n_estimators", "60", "--n_jobs", "1"])
        self.assertFalse(rf["test_scored"])
        self.assertLess(rf["metrics"]["val_random_forest"]["rmse_log"],
                        rf["metrics"]["val_train_median_baseline"]["rmse_log"])

        train = self.frame[self.frame.split == "train"]
        agent = FakeAgent(self.data["quality"], member_a_label_stats(train))
        vis_args = visual_integration.build_parser().parse_args(common + ["--output_dir", d["visual"], "--checkpoint", E0])
        vis = visual_integration.run(vis_args, agent=agent)
        self.assertTrue(vis["fingerprint_verified"])
        self.assertNotIn("train", vis["rows_by_split"])

        lr = price_regression.main(["--structural_dir", d["structural"], "--visual_dir", d["visual"],
                                    "--output_dir", d["price_model"], "--n_boot", "100"])
        self.assertIn(lr["selected"], ("combined_lr", "combined_probs_lr"))
        self.assertGreater(lr["cv_rmse_log_gain_vs_structural_lr"], 0)
        coef = {c["term"]: c for c in lr["coefficients"]["combined_lr"]}
        self.assertGreater(coef["condition_score"]["coef"], 0)

        eval_args = ["--structural_dir", d["structural"], "--visual_dir", d["visual"],
                     "--price_model_dir", d["price_model"], "--output_dir", d["evaluation"], "--n_boot", "200"]
        gate = price_evaluate.main(eval_args)
        self.assertEqual(gate["evaluation_count"], 1)
        metrics = pd.read_csv(os.path.join(d["evaluation"], "test_metrics.csv")).set_index("model")
        self.assertLess(metrics.loc[lr["selected"], "rmse_log"], metrics.loc["structural_lr", "rmse_log"])
        self.assertLess(metrics.loc["rf_structural", "rmse_log"], metrics.loc["train_median", "rmse_log"])
        for name in ("pred_vs_actual.png", "residuals.png", "error_by_price_quintile.png",
                     "rf_feature_importance.png", "lr_coefficients.png"):
            self.assertTrue(os.path.isfile(os.path.join(d["evaluation"], "figures", name)), name)
        self.assertTrue(os.path.isfile(os.path.join(d["evaluation"], "evaluation_report.md")))

        self.assertEqual(gate["status"], "completed")
        with self.assertRaises(FileExistsError):  # test set is sealed
            price_evaluate.main(eval_args)
        again = price_evaluate.main(eval_args + ["--allow_reevaluation", "--no_figures"])
        self.assertEqual(again["evaluation_count"], 2)
        self.assertTrue(again["reevaluation"])

        # A crash after the test set is opened still leaves a "started" gate.
        crash_dir = os.path.join(out, "evaluation_crash")
        original = price_evaluate.paired_bootstrap
        price_evaluate.paired_bootstrap = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            with self.assertRaises(RuntimeError):
                price_evaluate.main(eval_args[:-4] + ["--output_dir", crash_dir, "--n_boot", "10"])
        finally:
            price_evaluate.paired_bootstrap = original
        with open(os.path.join(crash_dir, price_evaluate.GATE_NAME), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["status"], "started")
        with self.assertRaises(FileExistsError):
            price_evaluate.main(eval_args[:-4] + ["--output_dir", crash_dir, "--n_boot", "10"])

        # Scores produced with --allow_unverified_split are refused downstream.
        scores_path = os.path.join(d["visual"], "visual_scores.csv")
        scores = pd.read_csv(scores_path, dtype={"image_id": str})
        scores.assign(visual_source=visual_integration.UNVERIFIED_SOURCE).to_csv(scores_path, index=False)
        with self.assertRaises(ValueError):
            price_regression.main(["--structural_dir", d["structural"], "--visual_dir", d["visual"],
                                   "--output_dir", os.path.join(out, "pm2"), "--n_boot", "10"])


@unittest.skipUnless(HAS_TORCH and os.path.isfile(E0), "needs torch/torchvision and the e0 checkpoint")
class RealCheckpointTests(TempDataMixin, unittest.TestCase):
    def test_e0_checkpoint_scores_heldout_rows_through_vision_agent(self):
        from src.vision_agent import VisionAgent

        agent = VisionAgent(checkpoint_path=E0, device="cpu")
        self.assertEqual(agent.label_stats["n_train_records"], 10829)
        self.assertEqual(len(agent.label_stats["city_counts"]), 399)
        rows = self.frame[self.frame.split == "test"].head(4)
        scores = visual_integration.score_heldout(agent, rows, E0, "sha", batch_size=2)
        self.assertEqual(list(scores.columns), visual_integration.VISUAL_COLUMNS)
        self.assertTrue(((scores.condition_score >= 0) & (scores.condition_score <= 1)).all())
        np.testing.assert_allclose(scores[["p_low", "p_average", "p_high"]].sum(axis=1), 1.0, atol=1e-6)
        # synthetic split cannot match e0's real training data -> fingerprint must fail
        problems = visual_integration.checkpoint_fingerprint_problems(
            agent.label_stats, self.frame[self.frame.split == "train"])
        self.assertTrue(problems)


if __name__ == "__main__":
    unittest.main()
