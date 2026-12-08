"""Deterministic RFdiffusion binder regressions, runnable without model weights."""

import argparse
import json
import logging
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from load_components import load_components, load_source


class Config(dict):
    __getattr__ = dict.__getitem__


def atom(serial, name, residue, chain, number, xyz, *, alt=" ", insertion=" ",
         occupancy=1., record="ATOM"):
    return (
        f"{record:<6}{serial:5d} {name:>4}{alt}{residue:>3} {chain}{number:4d}{insertion}   "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occupancy:6.2f}{0.:6.2f}"
    )


def pdb_keys(path):
    return [
        (line[21], int(line[22:26]))
        for line in path.read_text().splitlines()
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA"
    ]


def fake_diffuser():
    # Keep both production forward kernels. Avoid the expensive cached SO(3)
    # table by supplying controlled rotation vectors at its sampling boundary.
    instance = diffusion.Diffuser.__new__(diffusion.Diffuser)
    instance.T = 50
    instance.crd_scale = 0.25
    instance.eucl_diffuser = diffusion.EuclideanDiffuser(50, .01, .07)
    rotations = diffusion.IGSO3.__new__(diffusion.IGSO3)
    rotations.T = 50
    rotations.sample_vec = lambda times, n_samples: np.zeros((len(times), n_samples, 3))
    instance.so3_diffuser = rotations
    return instance


class BinderRegression(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        np.random.seed(41)
        torch.manual_seed(41)

    def sampler(self, target, contig, hotspots=None, *, width=24, partial=None,
                provide=None, sidechains=True):
        runner = runners.SelfConditioning.__new__(runners.SelfConditioning)
        runner._log = logging.getLogger("test")
        runner.device = torch.device("cpu")
        runner.inf_conf = Config(
            input_pdb=str(target), cyclic=False, align_motif=True,
            design_startnum=0, num_designs=1, cautious=False,
            write_trajectory=True, empty_cache_per_design=False, final_step=50,
            deterministic=True,
        )
        runner.contig_conf = Config(contigs=[contig], provide_seq=provide)
        runner.ppi_conf = Config(hotspot_res=hotspots)
        runner.potential_conf = Config(guiding_potentials=None, guide_scale=1, guide_decay="constant")
        runner.diffuser_conf = Config(T=50, partial_T=partial)
        runner.preprocess_conf = Config(
            d_t1d=width, sidechain_input=False, motif_sidechain_input=sidechains,
        )
        runner._conf = Config(contigmap=runner.contig_conf, inference=runner.inf_conf)
        runner.symmetry = None
        runner.diffuser = fake_diffuser()
        runner.construct_denoiser = lambda L, visible: iu.Denoise(
            T=50, L=L, diffuser=runner.diffuser, potential_manager=runner.potential_manager,
            b_0=.01, b_T=.07, crd_scale=.25, noise_scale_ca=0., noise_scale_frame=0.,
        )
        return runner

    def test_hotspots_in_actual_template_plane(self):
        runner = self.sampler(INSULIN, "A1-150/0 70-70", ["A59", "A83", "A91", "A59"])
        xt, seq = runner.sample_init()
        features = runner._preprocess(seq, xt, 25)[5]
        self.assertEqual(features.shape, (1, 1, 220, 24))
        self.assertEqual(features[0, 0, :, 23].nonzero().flatten().tolist(), [128, 152, 160])
        self.assertEqual(features[..., 22].count_nonzero().item(), 0)
        self.assertEqual(runner.chain_idx[128], "A")
        self.assertEqual(runner.idx_pdb[128], 59)

    def test_hotspot_unknown_cropped_binder_role_and_malformed(self):
        for label in ("Z9", "A100", "A1", "59", "A2B"):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "hotspot|Hotspot"):
                self.sampler(INSULIN, "2/A1-1/2 A2-4/0", [label]).sample_init()
        runner = self.sampler(INSULIN, "2/A1-1/2 A2-4/0", ["A3"])
        runner.sample_init()
        self.assertEqual(runner.hotspot_0idx, [6])
        self.assertEqual(runner.chain_idx, ["B"] * 5 + ["A"] * 3)

    def test_hotspot_rejects_checkpoint_without_channel(self):
        runner = self.sampler(INSULIN, "5 A2-4/0", ["A3"], width=22)
        with self.assertRaisesRegex(ValueError, "checkpoint has no hotspot"):
            runner.sample_init()

    def test_empty_and_unspecified_hotspots(self):
        self.assertIsNone(iu.get_idx0_hotspots({}, Config(hotspot_res=None), 3))
        self.assertEqual(iu.get_idx0_hotspots({}, Config(hotspot_res=[]), 3), [])
        with self.assertRaisesRegex(ValueError, "receptor"):
            iu.get_idx0_hotspots({}, Config(hotspot_res=["A3"]), 3)

    def test_fragment_overlap_and_provide_seq_bounds(self):
        pdb = {"pdb_idx": [("A", i) for i in range(1, 11)]}
        for spec in ("A1-5/A4-8/0 3", "A1-5/0 A4-8/0 3"):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "Overlapping"):
                ContigMap(pdb, [spec])
        valid = ContigMap(pdb, ["A1-3/A5-8/0 3"])
        self.assertEqual(valid.rf[3:7], [203, 204, 205, 207])
        for bad in ("1-99", "6-9", "-1", "3-1", "5", "2--4", "X"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "provide_seq"):
                ContigMap(pdb, ["5"], provide_seq=[bad])
        valid = ContigMap(pdb, ["5"], provide_seq=["0", "2-4"])
        self.assertEqual(valid.inpaint_seq.tolist(), [True, False, True, True, True])
        with self.assertRaisesRegex(ValueError, "provide_seq requires positive"):
            self.sampler(INSULIN, "5", provide=["0"]).sample_init()

    def test_partial_time_rejects_negative_fractional_and_excess_values(self):
        for time in (-1, 0.5, 51):
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "partial_T"):
                self.sampler(INSULIN, "5", partial=time, provide=["0"]).sample_init()

    def test_partial_diffusion_provides_requested_input_sequence(self):
        runner = self.sampler(INSULIN, str(len(INPUT["pdb_idx"])), partial=10, provide=["2-3"])
        xt, seq = runner.sample_init()
        self.assertEqual(runner.t_step_input, 10)
        self.assertTrue(torch.isfinite(xt[:, :3]).all())
        self.assertEqual(seq.argmax(-1)[2:4].tolist(), INPUT["seq"][2:4].tolist())
        self.assertEqual(seq.argmax(-1)[[0, 1, 4]].tolist(), [21, 21, 21])

    def test_first_pdb_model_and_coherent_alternate_selection(self):
        lines = [
            "MODEL        1",
            atom(1, "N", "LEU", "A", 42, (-1, 0, 0)),
            atom(2, "CA", "LEU", "A", 42, (1, 0, 0), alt="A", occupancy=.75),
            atom(3, "CA", "LEU", "A", 42, (9, 0, 0), alt="B", occupancy=.25),
            atom(4, "CB", "LEU", "A", 42, (2, 0, 0), alt="A", occupancy=.75),
            atom(5, "CG", "LEU", "A", 42, (8, 0, 0), alt="B", occupancy=.85),
            "ENDMDL",
            "MODEL        2",
            atom(6, "CA", "ALA", "A", 42, (16, 0, 0)),
            "ENDMDL",
        ]
        parsed = iu.parse_pdb_lines(lines)
        self.assertEqual(parsed["pdb_idx"], [("A", 42)])
        self.assertEqual(parsed["seq"].tolist(), [util.aa2num["LEU"]])
        np.testing.assert_equal(parsed["xyz"][0, :6, 0], [-1, 1, np.nan, np.nan, 2, np.nan])
        self.assertFalse(parsed["mask"][0, 5])

    def test_shared_ca_alternate_tie_and_blank_chain(self):
        lines = [
            atom(1, "CA", "ALA", " ", 42, (7, 0, 0)),
            atom(2, "CB", "ALA", " ", 42, (9, 0, 0), alt="B", occupancy=.5),
            atom(3, "CB", "ALA", " ", 42, (2, 0, 0), alt="A", occupancy=.5),
        ]
        parsed = iu.parse_pdb_lines(lines)
        self.assertEqual(parsed["pdb_idx"], [("", 42)])
        np.testing.assert_equal(parsed["xyz"][0, [1, 4], 0], [7, 2])

    def test_reject_actual_pdb_identity_collisions(self):
        ordinary = atom(1, "CA", "ALA", "A", 42, (1, 0, 0))
        inserted = atom(2, "CA", "GLY", "A", 42, (9, 0, 0), insertion="A")
        with self.assertRaisesRegex(ValueError, "Insertion-coded residue"):
            iu.parse_pdb_lines([ordinary, inserted])
        with self.assertRaisesRegex(ValueError, "Duplicate atom"):
            iu.parse_pdb_lines([ordinary, ordinary])
        with self.assertRaisesRegex(ValueError, "Repeated PDB residue"):
            iu.parse_pdb_lines([ordinary, "TER", ordinary])

    def test_missing_fixed_backbone_and_optional_oxygen(self):
        lines = INSULIN.read_text().splitlines()
        key = ("A", 59)
        def without(name):
            return "\n".join(
                line for line in lines
                if not (
                    line.startswith("ATOM  ") and (line[21], int(line[22:26])) == key
                    and line[12:16].strip() == name
                )
            ) + "\n"

        with tempfile.TemporaryDirectory(dir=REPORT.parent) as tmp:
            path = Path(tmp) / "missing.pdb"
            path.write_text(without("N"))
            with self.assertRaisesRegex(ValueError, "Missing N, CA or C.*59"):
                self.sampler(path, "5 A58-60/0", ["A59"]).sample_init()
            path.write_text(without("O"))
            runner = self.sampler(path, "5 A58-60/0", ["A59"])
            xt, seq = runner.sample_init()
            target_row = runner.hotspot_0idx[0]
            self.assertTrue(xt[target_row, 3].isnan().all())
            torsions = runner._preprocess(seq, xt, 25)[8].reshape(-1, 10, 3)
            torch.testing.assert_close(torsions[target_row, 2], torch.tensor([1., 0., 0.]))
            out = Path(tmp) / "out.pdb"
            util.writepdb(out, xt[:, :4], seq.argmax(-1), idx_pdb=runner.idx_pdb,
                          chain_idx=runner.chain_idx)
            self.assertNotIn("nan", out.read_text().lower())
            self.assertIn(key, pdb_keys(out))

    def test_template_torsions_stop_at_chain_and_crop_boundaries(self):
        runner = self.sampler(INSULIN, "5 A58-60/A65-67/0", ["A59"], sidechains=False)
        xt, seq = runner.sample_init()
        self.assertTrue(torch.isfinite(xt[runner.binderlen:, 3]).all())
        self.assertTrue(xt[runner.binderlen:, 4:].isnan().all())
        original = xt.clone()
        torsions = runner._preprocess(seq, xt, 25)[8].reshape(-1, 10, 3)
        for left, right in ((4, 5), (7, 8)):
            torch.testing.assert_close(torsions[left, 0], torch.tensor([1., 0., 0.]))
            torch.testing.assert_close(torsions[right, 1], torch.tensor([1., 0., 0.]))
        self.assertEqual(torsions[5, 0, 2].item(), 1)
        self.assertEqual(torsions[6, 1, 2].item(), 1)
        self.assertEqual(torsions[0, 2, 2].item(), 0)
        torch.testing.assert_close(xt, original, equal_nan=True)

    def test_optional_sidechain_input_masks_sequence_hidden_rows(self):
        runner = self.sampler(INSULIN, "5 A58-60/0", ["A59"])
        xt, seq = runner.sample_init()
        xt[:5, 4] = torch.tensor([1., 2., 3.])
        runner.preprocess_conf.sidechain_input = True
        template_xyz = runner._preprocess(seq, xt, 25)[7][0, 0]
        self.assertTrue(template_xyz[:5, 4].isnan().all())
        torch.testing.assert_close(template_xyz[5:, 4], xt[5:, 4], equal_nan=True)
        self.assertTrue(torch.isfinite(xt[:5, 4]).all())

    def test_reverse_step_keeps_fixed_backbone_with_sidechains_disabled(self):
        runner = self.sampler(INSULIN, "5 A58-60/0", ["A59"], sidechains=False)
        xt, _ = runner.sample_init()
        px0 = xt.clone()
        px0[:5] += torch.tensor([2., 0., 0.])
        so3 = runner.diffuser.so3_diffuser
        so3.step_size = 1 / 50
        so3.g = lambda t: torch.tensor(1.)
        so3.score_norm = lambda t, theta: -theta
        next_pose, _ = runner.denoiser.get_next_pose(
            xt, px0, 20, runner.diffusion_mask[0], include_motif_sidechains=False
        )
        torch.testing.assert_close(next_pose[5:, :4], xt[5:, :4], rtol=0, atol=0)
        self.assertTrue(next_pose[5:, 4:].isnan().all())
        self.assertTrue(torch.isfinite(next_pose[:, :3]).all())
        self.assertGreater(torch.linalg.norm(next_pose[:5, 1] - xt[:5, 1]).item(), 0.)

    def test_chi_validity_reduces_the_defining_atom_axis(self):
        seq = torch.tensor([[util.aa2num["ARG"]]])
        chi_atoms = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6], [1, 2, 3, 7]])
        indices = chi_atoms.expand(22, -1, -1)
        atoms = torch.tensor([[[False, True, True, True, True, False, True, True]]])
        self.assertEqual(util.get_tor_mask(seq, indices, atoms)[0, 0, 3:7].tolist(),
                         [True, False, True, True])

    def predicted_complex(self, runner):
        xt, _ = runner.sample_init()
        # A continuous binder backbone, away from the receptor for a clean control.
        xt[:runner.binderlen, :4] = torch.from_numpy(
            INPUT["xyz"][9:9 + runner.binderlen, :4]
        ) + torch.tensor([40., 0., 0.])
        return xt

    def assess(self, runner, raw):
        keys = list(zip(runner.chain_idx, runner.idx_pdb))
        return iu.assess_binder_complex(
            raw[:, :4], runner.binderlen, runner.contig_map, runner.target_feats,
            runner.hotspot_0idx, keys,
        )

    def test_reference_fit_aligns_binder_preserves_raw_and_restores_target(self):
        runner = self.sampler(INSULIN, "2/A55-56/2 A58-60/0", ["A59"])
        xt = self.predicted_complex(runner)
        original = runner.target_feats["xyz_27"][57:60, :4]
        xt[6:, :4] = original
        # The binder contains a fixed motif. Only the receptor defines the fit.
        rot = torch.tensor(Rotation.from_rotvec([.15, -.4, .27]).as_matrix(), dtype=xt.dtype)
        raw = xt @ rot.T + torch.tensor([4., -3., 1.])
        snapshot = raw.clone()
        reference_pose, qc = self.assess(runner, raw)
        torch.testing.assert_close(reference_pose, xt[:, :4], atol=2e-4, rtol=0, equal_nan=True)
        torch.testing.assert_close(raw, snapshot, equal_nan=True)
        self.assertEqual(qc["status"], "retained")
        self.assertLess(qc["raw"]["target_backbone_rmsd_a"], 1e-5)
        self.assertEqual(qc["reference_target"]["target_backbone_rmsd_a"], 0.)

    def test_modest_target_movement_and_absent_contacts_are_retained(self):
        runner = self.sampler(INSULIN, "5 A58-60/0", ["A59"])
        raw = self.predicted_complex(runner)
        raw[6, :4] += torch.tensor([0.6, 0., 0.])
        _, qc = self.assess(runner, raw)
        self.assertEqual(qc["status"], "retained")
        self.assertIn("raw_no_ca_contacts", qc["flags"])
        self.assertGreater(qc["raw"]["target_backbone_rmsd_a"], .1)
        self.assertGreater(qc["raw"]["hotspot_local_backbone_rmsd_a"], .1)
        self.assertEqual(qc["reference_target"]["hotspot_local_backbone_rmsd_a"], 0.)
        self.assertEqual(qc["hotspot_pdb_idx"], [["A", 59]])

    def test_severe_interface_clashes_in_both_complexes_are_rejected(self):
        runner = self.sampler(INSULIN, "3 A58-60/0", ["A59"])
        raw = self.predicted_complex(runner)
        raw[:3, :4] = raw[3:, :4]
        _, qc = self.assess(runner, raw)
        self.assertEqual(qc["status"], "rejected")
        self.assertIn("severe_interface_clashes_in_both_complexes", qc["reasons"])
        for name in ("raw", "reference_target"):
            self.assertGreaterEqual(qc[name]["severe_clash_residue_pairs"], 3)
            self.assertGreaterEqual(qc[name]["ca_contact_pairs"], 3)
            self.assertAlmostEqual(qc[name]["hotspot_nearest_binder_ca_a"][0], 0., places=4)

    def test_variant_disagreement_is_retained_and_reported(self):
        runner = self.sampler(INSULIN, "3 A58-60/0 A65-80/0", ["A59"])
        raw = self.predicted_complex(runner)
        raw[3:, :4] = runner.target_feats["xyz_27"][runner.contig_map.ref_idx0_receptor, :4]
        raw[3:6, :4] += torch.tensor([75., 0., 0.])
        raw[:3, :4] = raw[3:6, :4]
        _, qc = self.assess(runner, raw)
        self.assertEqual(qc["status"], "retained")
        self.assertIn("raw_backbone_clashes", qc["flags"])
        self.assertEqual(qc["reference_target"]["severe_clash_residue_pairs"], 0)
        self.assertEqual(qc["reference_target"]["ca_contact_pairs"], 0)

    def test_invalid_mapping_and_nonfinite_backbone_are_rejected(self):
        runner = self.sampler(INSULIN, "5 A58-60/0", ["A59"])
        raw = self.predicted_complex(runner)
        rows = runner.contig_map.ref_idx0_receptor
        rows[0], rows[1] = rows[1], rows[0]
        reference_pose, qc = self.assess(runner, raw)
        self.assertIsNone(reference_pose)
        self.assertEqual(qc["reasons"], ["invalid_target_mapping"])
        rows[0], rows[1] = rows[1], rows[0]
        raw[0, 0] = float("nan")
        reference_pose, qc = self.assess(runner, raw)
        self.assertIsNone(reference_pose)
        self.assertEqual(qc["reasons"], ["nonfinite_required_backbone"])

    def test_gross_binder_distortion_is_rejected(self):
        runner = self.sampler(INSULIN, "5 A58-60/0", [])
        raw = self.predicted_complex(runner)
        raw[2, :4] += torch.tensor([50., 0., 0.])
        _, qc = self.assess(runner, raw)
        self.assertEqual(qc["status"], "rejected")
        self.assertIn("gross_binder_backbone_distortion", qc["reasons"])
        self.assertIsNone(qc["raw"]["hotspot_local_backbone_rmsd_a"])

    def test_exported_pdb_trajectories_and_trb_share_residue_keys(self):
        class Hydra:
            @staticmethod
            def main(**kwargs):
                return lambda main: main

        cli = load_source(
            REPO, "rf_test_cli", "scripts/run_inference.py",
            omit=("omegaconf", "hydra", "hydra.core.hydra_config"),
            OmegaConf=SimpleNamespace(
                to_container=lambda obj, **kwargs: json.loads(json.dumps(obj))
            ),
            hydra=Hydra, HydraConfig=object,
        )
        with tempfile.TemporaryDirectory(dir=REPORT.parent) as tmp:
            lines = INSULIN.read_text().splitlines()
            source = [
                line for line in lines if line.startswith("ATOM  ") and line[21] == "A"
                and int(line[22:26]) in (58, 59, 60, 65, 66)
            ]
            target = Path(tmp) / "target.pdb"
            target.write_text("\n".join(
                line if int(line[22:26]) < 65 else line[:21] + "B" + line[22:]
                for line in source
            ) + "\n")
            runner = self.sampler(target, "5 A58-60/0 B65-66/0", ["A59", "B66"])
            xt = self.predicted_complex(runner)
            plddt = torch.ones((1, len(xt)))
            runner.model = lambda *a, **k: (None, None, xt[None, :, :3], None, None, None, plddt)
            # Keep the real final-step path and use a known all-atom prediction.
            raw = xt + 3
            raw[6, :4] += torch.tensor([0.5, 0., 0.])
            runner.allatom = lambda *a: (None, raw[None])
            out = Path(tmp) / "design"
            runner.inf_conf.output_prefix = str(out)
            with patch.object(iu, "sampler_selector", return_value=runner):
                cli.main(Config(deterministic=True, inference=runner.inf_conf, seed=41))
            trb = pickle.loads(Path(f"{out}_0.trb").read_bytes())
            final = Path(f"{out}_0.pdb")
            expected = list(zip(runner.chain_idx, runner.idx_pdb))
            self.assertEqual(pdb_keys(final), expected)
            self.assertEqual(trb["output_pdb_idx"], expected)
            self.assertEqual(trb["complex_con_hal_pdb_idx"], expected[5:])
            self.assertEqual(trb["hotspot_pdb_idx"], [expected[i] for i in runner.hotspot_0idx])
            self.assertEqual(trb["hotspot_idx0"], runner.hotspot_0idx)
            for name in ("Xt-1", "pX0"):
                trajectory = Path(tmp) / "traj" / f"design_0_{name}_traj.pdb"
                self.assertEqual(pdb_keys(trajectory), expected)
                self.assertTrue(trajectory.read_text().startswith("MODEL"))
            parsed = iu.parse_pdb(final)
            np.testing.assert_allclose(parsed["xyz"][:, :4], raw[:, :4], rtol=0, atol=.001)
            reference = iu.parse_pdb(target)
            reference_output = iu.parse_pdb(Path(f"{out}_0_ref_target.pdb"))
            self.assertEqual(expected, reference_output["pdb_idx"])
            np.testing.assert_allclose(reference_output["xyz"][5:, :4], reference["xyz"][:, :4],
                                       rtol=0, atol=.001)
            qc = json.loads(Path(f"{out}_0_qc.json").read_text())
            self.assertEqual(qc, trb["qc"])
            self.assertGreater(qc["raw"]["target_backbone_rmsd_a"], .1)
            self.assertEqual(qc["reference_target"]["target_backbone_rmsd_a"], 0.)

            # A second generated design has an unambiguous splice distortion.
            raw[2, :4] += torch.tensor([50., 0., 0.])
            runner.inf_conf.design_startnum = 1
            with patch.object(iu, "sampler_selector", return_value=runner):
                cli.main(Config(deterministic=True, inference=runner.inf_conf, seed=41))
            reject = json.loads(Path(f"{out}_1_qc.json").read_text())
            self.assertEqual(reject["status"], "rejected")
            self.assertFalse(Path(f"{out}_1.pdb").exists())
            self.assertFalse(Path(f"{out}_1_ref_target.pdb").exists())
            self.assertFalse(Path(f"{out}_1.trb").exists())
            self.assertFalse(list((Path(tmp) / "traj").glob("design_1*")))

    def test_multimodel_writer_preserves_row_labels_in_each_frame(self):
        coords = torch.ones(2, 3, 14, 3)
        with tempfile.TemporaryDirectory(dir=REPORT.parent) as tmp:
            out = Path(tmp) / "traj.pdb"
            util.writepdb_multi(out, coords, torch.ones(3), torch.full((3,), 7),
                                chain_ids=["B", "A", "A"], idx_pdb=[1, 59, 90])
            self.assertEqual(pdb_keys(out), [("B", 1), ("A", 59), ("A", 90)] * 2)
            self.assertEqual(out.read_text().count("ENDMDL"), 2)
            self.assertEqual(iu.parse_pdb(out)["pdb_idx"], [("B", 1), ("A", 59), ("A", 90)])

    def test_identity_rotation_and_optional_mask(self):
        so3 = fake_diffuser().so3_diffuser
        so3.step_size = 1 / 50
        so3.g = lambda t: torch.tensor(1.)
        so3.score_norm = lambda t, theta: -np.ones_like(theta)
        reference = np.repeat(np.eye(3)[None], 3, axis=0)
        current = Rotation.from_rotvec([[0, 0, 0], [0, 0, .2], [0, .2, 0]]).as_matrix()
        rotation = so3.reverse_sample_vectorized(
            current, reference, 20, noise_level=0, mask=torch.tensor([False, True, False])
        ).numpy()
        np.testing.assert_allclose(rotation[:2], current[:2], atol=1e-12)
        self.assertAlmostEqual(Rotation.from_matrix(rotation[2]).magnitude(), .18)

    def test_terminal_translation_posterior(self):
        beta, _, abar = diffusion.get_beta_schedule(50, .01, .07, "linear")
        clean = torch.randn(4, 14, 3)
        noised = torch.randn(4, 14, 3)
        mu, var = iu.get_mu_xt_x0(noised, clean, 1, beta, abar)
        torch.testing.assert_close(mu, clean[:, 1])
        self.assertEqual(var.item(), 0)
        _, var = iu.get_mu_xt_x0(noised, clean, 2, beta, abar)
        self.assertAlmostEqual(var.item(), 0.021611, places=7)

    def test_typed_checkpoint_override_preserves_false(self):
        runner = runners.Sampler.__new__(runners.Sampler)
        runner._conf = {"model": {}, "diffuser": {}, "preprocess": {"motif_sidechain_input": False}}
        runner.ckpt = {"config_dict": {"preprocess": {"motif_sidechain_input": True}}}

        def read(config, key):
            section, setting = key.split(".")
            return config[section][setting]

        def write(config, key, value, merge):
            section, setting = key.split(".")
            config[section][setting] = value

        hydra = SimpleNamespace(
            initialized=lambda: True,
            get=lambda: Config(overrides=Config(task=["preprocess.motif_sidechain_input=False"])),
        )
        with patch.object(runners, "HydraConfig", hydra, create=True), patch.object(
            runners, "OmegaConf", SimpleNamespace(select=read, update=write), create=True
        ):
            runner.assemble_config_from_chk()
        self.assertIs(runner._conf["preprocess"]["motif_sidechain_input"], False)

    def test_optional_checkpoint_and_gpu_inference(self):
        if not ARGS.end_to_end:
            self.skipTest("end_to_end is disabled in config.yaml")
        unavailable = []
        if not torch.cuda.is_available():
            unavailable.append("CUDA unavailable")
        if not ARGS.checkpoint.is_file():
            unavailable.append(f"checkpoint missing: {ARGS.checkpoint}")
        if IMPORT_MODE != "normal imports":
            unavailable.append("full RFdiffusion dependencies unavailable")
        if unavailable:
            self.skipTest(", ".join(unavailable))

        folder = REPORT.parent.parent / "end_to_end"
        folder.mkdir(parents=True, exist_ok=True)
        cwd = Path(tempfile.mkdtemp(prefix="inference_", dir=folder))
        env = dict(os.environ, DGLBACKEND="pytorch", PYTHONPATH=os.pathsep.join(
            [str(REPO), str(REPO / "env/SE3Transformer"), os.environ.get("PYTHONPATH", "")]
        ))
        cmd = [
            sys.executable, "-B", str(REPO / "scripts/run_inference.py"),
            f"inference.ckpt_override_path={ARGS.checkpoint}", f"inference.input_pdb={INSULIN}",
            f"inference.output_prefix={cwd / 'design'}", "inference.num_designs=1",
            f"inference.schedule_directory_path={folder / 'schedules'}",
            "inference.deterministic=True", "inference.cautious=False",
            "contigmap.contigs=[35 A1-150/0]",
            "ppi.hotspot_res=[A59,A83,A91]", "diffuser.T=15", "hydra.run.dir=.",
        ]
        logfile = REPORT.parent.parent / "logs" / "end_to_end.log"
        with logfile.open("w") as log:
            subprocess.run(cmd, check=True, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=1200)
        qc = json.loads((cwd / "design_0_qc.json").read_text())
        final = cwd / "design_0.pdb"
        reference = cwd / "design_0_ref_target.pdb"
        if qc["status"] == "rejected":
            self.assertTrue(qc["reasons"])
            self.assertFalse(final.exists())
            self.assertFalse(reference.exists())
            return
        trb = pickle.loads((cwd / "design_0.trb").read_bytes())
        self.assertEqual(pdb_keys(final), trb["output_pdb_idx"])
        self.assertEqual(pdb_keys(reference), trb["output_pdb_idx"])
        self.assertEqual(trb["hotspot_pdb_idx"], [("A", 59), ("A", 83), ("A", 91)])
        np.testing.assert_allclose(iu.parse_pdb(reference)["xyz"][35:, :3], INPUT["xyz"][:150, :3],
                                   rtol=0, atol=.001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--end-to-end", action="store_true")
    ARGS = parser.parse_args()
    REPO = ARGS.repo.resolve()
    REPORT = ARGS.report.resolve()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    runners, iu, IMPORT_MODE = load_components(REPO)
    from rfdiffusion import diffusion, util
    from rfdiffusion.contigs import ContigMap

    INSULIN = REPO / "examples/input_pdbs/insulin_target.pdb"
    INPUT = iu.parse_pdb(INSULIN)
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BinderRegression)
    )
    failed_methods = {
        getattr(test, "test_case", test).id()
        for test, _ in result.failures + result.errors
    }
    REPORT.write_text(json.dumps({
        "repository": str(REPO),
        "imports": IMPORT_MODE,
        "torch": torch.__version__,
        "run": result.testsRun,
        "passed": result.testsRun - len(failed_methods) - len(result.skipped),
        "failed_methods": sorted(failed_methods),
        "failures": [(str(test), text) for test, text in result.failures],
        "errors": [(str(test), text) for test, text in result.errors],
        "skipped": [(str(test), reason) for test, reason in result.skipped],
    }, indent=2) + "\n")
    sys.exit(not result.wasSuccessful())
