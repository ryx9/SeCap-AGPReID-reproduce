import itertools
import random
import unittest

import torch
import torch.nn.functional as F

from demo.app import (
    TrackBank,
    linear_sum_assignment_min,
    suppress_duplicate_detections,
)


def _unit_vec(seed: int, dim: int = 64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(dim, generator=g), dim=0)


def _blend(base: torch.Tensor, noise: torch.Tensor, target_cos: float) -> torch.Tensor:
    """Return a unit vector whose cosine similarity to `base` is approximately `target_cos`."""
    orth = noise - float(base @ noise) * base
    orth = F.normalize(orth, dim=0)
    sin_part = max(0.0, 1.0 - target_cos * target_cos) ** 0.5
    return F.normalize(target_cos * base + sin_part * orth, dim=0)


class TestTrackBankReID(unittest.TestCase):
    def test_hungarian_matches_bruteforce_rectangular(self):
        rng = random.Random(42)
        for n_rows, n_cols in [(0, 3), (3, 0), (1, 1), (3, 3), (3, 5), (5, 3), (4, 6)]:
            mat = [[rng.uniform(0.0, 10.0) for _ in range(n_cols)] for _ in range(n_rows)]
            pairs = linear_sum_assignment_min(mat)
            expected_k = min(n_rows, n_cols)
            self.assertEqual(len(pairs), expected_k)
            self.assertEqual(len({r for r, _ in pairs}), expected_k)
            self.assertEqual(len({c for _, c in pairs}), expected_k)
            got_cost = sum(mat[r][c] for r, c in pairs)

            if expected_k > 0:
                if n_rows <= n_cols:
                    best = min(
                        sum(mat[r][perm[r]] for r in range(n_rows))
                        for perm in itertools.permutations(range(n_cols), n_rows)
                    )
                else:
                    best = min(
                        sum(mat[perm[c]][c] for c in range(n_cols))
                        for perm in itertools.permutations(range(n_rows), n_cols)
                    )
                self.assertAlmostEqual(got_cost, best, places=6)

    def test_duplicate_suppression_drops_nested_clone_but_keeps_background_person(self):
        e_fg = _unit_vec(1)
        e_bg = _unit_vec(2)
        e_clone = _blend(e_fg, _unit_vec(3), 0.92)

        boxes = [
            (100, 10, 400, 460),  # foreground person
            (160, 180, 220, 320),  # distinct high-conf background person inside fg box
            (120, 40, 280, 260),  # nested low-conf partial duplicate of fg person
        ]
        confs = [0.88, 0.82, 0.28]
        embs = torch.stack([e_fg, e_bg, e_clone])

        kept_pre, _ = suppress_duplicate_detections(boxes, confs, embs=None)
        self.assertIn(0, kept_pre)
        self.assertIn(1, kept_pre)  # background person preserved

        kept_post, _ = suppress_duplicate_detections(boxes, confs, embs=embs)
        self.assertEqual(sorted(kept_post), [0, 1])  # clone dropped, bg person kept

    def test_fast_motion_and_brief_drop_preserves_id(self):
        bank = TrackBank(sim_threshold=0.38)
        e1 = _unit_vec(10)
        # Walk smoothly across frames so velocity is estimated
        for step in range(4):
            x = 50 + step * 35
            hits = bank.assign([(x, 100, x + 50, 260)], torch.stack([e1]), torch, confs=[0.85])
            self.assertEqual(hits[0][1], "Person 1")
        # 2 missed YOLO frames
        bank.assign([], None, torch, confs=[])
        bank.assign([], None, torch, confs=[])
        # Reappears further right (zero raw IoU with last box, but matches velocity + Re-ID)
        x = 50 + 6 * 35
        e1_turn = _blend(e1, _unit_vec(11), 0.34)
        hits = bank.assign([(x, 100, x + 50, 260)], torch.stack([e1_turn]), torch, confs=[0.80])
        self.assertEqual(hits[0][1], "Person 1")
        self.assertEqual(bank.unique_count(), 1)

    def test_momentary_turn_low_sim_high_iou_does_not_spawn_new_id(self):
        bank = TrackBank(sim_threshold=0.38)
        e1 = _unit_vec(20)
        box = (100, 100, 170, 280)
        hits = bank.assign([box], torch.stack([e1]), torch, confs=[0.90])
        self.assertEqual(hits[0][1], "Person 1")

        # Sharp 180-deg turn on same position -> appearance dips to 0.20, IoU stays high
        e1_back = _blend(e1, _unit_vec(21), 0.20)
        hits = bank.assign([(104, 102, 174, 282)], torch.stack([e1_back]), torch, confs=[0.80])
        self.assertEqual(hits[0][1], "Person 1")
        self.assertEqual(bank.unique_count(), 1)

    def test_transient_false_positive_never_mints_id(self):
        bank = TrackBank(sim_threshold=0.38, min_confirm_frames=3)
        e1 = _unit_vec(30)
        e_fp = _unit_vec(31)
        bank.assign([(50, 100, 110, 260)], torch.stack([e1]), torch, confs=[0.90])
        self.assertEqual(bank.unique_count(), 1)

        # Single-frame false positive appears far away
        hits = bank.assign(
            [(50, 100, 110, 260), (500, 120, 540, 200)],
            torch.stack([e1, e_fp]),
            torch,
            confs=[0.90, 0.32],
        )
        self.assertEqual(bank.unique_count(), 1)
        tent = [h for h in hits if not h[3]]
        self.assertEqual(len(tent), 1)
        self.assertEqual(tent[0][1], "Matching...")

        # Disappears for several frames -> expires without ever minting Person 2
        for _ in range(7):
            bank.assign([(50, 100, 110, 260)], torch.stack([e1]), torch, confs=[0.90])
        self.assertEqual(bank.unique_count(), 1)

    def test_reentry_opposite_side_recovers_via_tentative_consensus(self):
        bank = TrackBank(sim_threshold=0.38, min_confirm_frames=3)
        e1 = _unit_vec(40)
        # Person 1 established on left side
        for _ in range(4):
            hits = bank.assign([(40, 80, 110, 260)], torch.stack([e1]), torch, confs=[0.90])
            self.assertEqual(hits[0][1], "Person 1")

        # Leaves scene for 25 frames
        for _ in range(25):
            bank.assign([], None, torch, confs=[])

        # Re-enters on right side: frame 1 partial edge crop (sim=0.30 < 0.38)
        e_edge1 = _blend(e1, _unit_vec(41), 0.30)
        hits1 = bank.assign([(700, 80, 760, 240)], torch.stack([e_edge1]), torch, confs=[0.65])
        self.assertFalse(hits1[0][3])  # held tentative, NOT immediately minted as Person 2
        self.assertEqual(bank.unique_count(), 1)

        # Frame 2 clearer body crop (sim=0.37, averaged consensus >= 0.34 -> recovers Person 1!)
        e_edge2 = _blend(e1, _unit_vec(42), 0.42)
        hits2 = bank.assign([(690, 80, 755, 255)], torch.stack([e_edge2]), torch, confs=[0.80])
        self.assertEqual(hits2[0][1], "Person 1")
        self.assertTrue(hits2[0][3])
        self.assertEqual(bank.unique_count(), 1)
        self.assertGreaterEqual(bank.stats()["reid_recoveries"], 1)

    def test_online_consolidation_merges_late_turn_without_false_merge(self):
        bank = TrackBank(sim_threshold=0.38, min_confirm_frames=3)
        e1_front = _unit_vec(50)
        e1_back = _blend(e1_front, _unit_vec(51), 0.10)  # completely unseen back angle

        # Establish Person 1 from front view
        for _ in range(3):
            bank.assign([(50, 80, 120, 260)], torch.stack([e1_front]), torch, confs=[0.90])
        self.assertEqual(bank.unique_count(), 1)

        # Person 1 leaves for 20 frames
        for _ in range(20):
            bank.assign([], None, torch, confs=[])

        # Re-enters strictly from behind for 4 frames -> becomes temporary Person 2
        for i in range(4):
            bank.assign([(600 + i * 2, 80, 670 + i * 2, 260)], torch.stack([e1_back]), torch, confs=[0.85])
        self.assertEqual(bank.unique_count(), 2)

        # Turns around and shows front view again -> online consolidation merges back into Person 1!
        e_turn = _blend(e1_front, _unit_vec(52), 0.80)
        hits = bank.assign([(608, 80, 678, 260)], torch.stack([e_turn]), torch, confs=[0.90])
        self.assertEqual(hits[0][1], "Person 1")
        self.assertEqual(bank.unique_count(), 1)
        self.assertEqual(bank.stats()["consolidations"], 1)

    def test_cannot_link_prevents_merging_two_distinct_people(self):
        bank = TrackBank(sim_threshold=0.38, min_confirm_frames=2)
        e1 = _unit_vec(60)
        e2 = _blend(e1, _unit_vec(61), 0.25)

        # Both people stand side-by-side simultaneously -> cannot-link recorded
        for _ in range(3):
            hits = bank.assign(
                [(40, 80, 110, 260), (400, 80, 470, 260)],
                torch.stack([e1, e2]),
                torch,
                confs=[0.90, 0.90],
            )
        self.assertEqual(bank.unique_count(), 2)
        labels = sorted(h[1] for h in hits)
        self.assertEqual(labels, ["Person 1", "Person 2"])

        # Person 1 leaves; Person 2's embedding drifts close to Person 1 -> MUST NOT merge!
        e2_drift = _blend(e1, _unit_vec(62), 0.78)
        for _ in range(5):
            hits = bank.assign([(402, 80, 472, 260)], torch.stack([e2_drift]), torch, confs=[0.90])
        self.assertEqual(hits[0][1], "Person 2")
        self.assertEqual(bank.unique_count(), 2)
        self.assertEqual(bank.stats()["consolidations"], 0)

    def test_cross_camera_shared_bank_reidentifies_without_spatial_leak(self):
        bank = TrackBank(sim_threshold=0.38)
        e1 = _unit_vec(70)
        e2 = _unit_vec(71)

        # Person 1 seen on Camera 1 at left side
        hits_c1 = bank.assign([(50, 80, 120, 260)], torch.stack([e1]), torch, source_key="cam1", confs=[0.90])
        self.assertEqual(hits_c1[0][1], "Person 1")

        # Person 1 appears on Camera 2 at completely different coordinates -> re-identified as Person 1
        e1_c2 = _blend(e1, _unit_vec(72), 0.62)
        hits_c2 = bank.assign([(600, 100, 670, 280)], torch.stack([e1_c2]), torch, source_key="cam2", confs=[0.85])
        self.assertEqual(hits_c2[0][1], "Person 1")
        self.assertEqual(bank.unique_count(), 1)

        # Different person appears on Camera 2 at Camera 1's coordinates -> cam1 box must NOT cause spatial match!
        for _ in range(3):
            hits_c2_b = bank.assign([(50, 80, 120, 260)], torch.stack([e2]), torch, source_key="cam2", confs=[0.90])
        self.assertEqual(hits_c2_b[0][1], "Person 2")
        self.assertEqual(bank.unique_count(), 2)

        # Reset clears everything cleanly
        bank.reset()
        self.assertEqual(bank.unique_count(), 0)
        self.assertEqual(bank.stats()["reid_recoveries"], 0)

    def test_explicit_iou_min_sim_and_no_low_sim_update_prevents_low_fps_hijack(self):
        bank = TrackBank(
            sim_threshold=0.66,
            iou_threshold=0.35,
            iou_min_sim=0.52,
            max_spatial_age=2,
            max_views=6,
            min_confirm_frames=1,
            max_tentative_age=2,
            allow_low_sim_view_update=False,
        )
        self.assertAlmostEqual(bank.iou_min_sim, 0.52, places=6)

        e_alice = _unit_vec(80)
        e_stranger = _blend(e_alice, _unit_vec(81), 0.25)
        box = (120, 90, 190, 270)

        hits1 = bank.assign([box], torch.stack([e_alice]), torch, source_key="C1", confs=[0.88])
        self.assertEqual(hits1[0][1], "Person 1")

        # Next 2-fps frame: stranger steps into the exact same box (IoU ~ 0.90) with low similarity
        hits2 = bank.assign([(122, 91, 192, 271)], torch.stack([e_stranger]), torch, source_key="C1", confs=[0.85])
        self.assertEqual(hits2[0][1], "Person 2")
        self.assertEqual(bank.unique_count(), 2)
        # Alice's view memory must remain pure (only 1 view, not polluted by stranger)
        self.assertEqual(len(bank.refs[0]["views"]), 1)

    def test_min_confirm_frames_one_links_immediately_across_cameras(self):
        bank = TrackBank(
            sim_threshold=0.62,
            iou_threshold=0.35,
            iou_min_sim=0.48,
            max_spatial_age=2,
            min_confirm_frames=1,
            allow_low_sim_view_update=False,
        )
        e1 = _unit_vec(90)
        e2 = _unit_vec(91)
        e2_c6 = _blend(e2, _unit_vec(92), 0.78)

        # Frame 0: Person 1 establishes non-cold-start state
        bank.assign([(40, 80, 100, 240)], torch.stack([e1]), torch, source_key="C1", confs=[0.90])
        self.assertEqual(bank.unique_count(), 1)

        # Frame 1: Person 2 enters C1 and is simultaneously visible in C6
        hits_c1 = bank.assign(
            [(40, 80, 100, 240), (300, 80, 360, 240)],
            torch.stack([e1, e2]),
            torch,
            source_key="C1",
            confs=[0.90, 0.72],
        )
        self.assertEqual(hits_c1[1][1], "Person 2")
        self.assertTrue(hits_c1[1][3])

        hits_c6 = bank.assign(
            [(520, 110, 580, 270)],
            torch.stack([e2_c6]),
            torch,
            source_key="C6",
            confs=[0.75],
        )
        self.assertEqual(hits_c6[0][1], "Person 2")
        self.assertTrue(hits_c6[0][3])
        self.assertEqual(bank.unique_count(), 2)

    def test_vectorized_app_sim_matrix_matches_scalar_app_sim(self):
        bank = TrackBank(sim_threshold=0.50, max_views=6)
        e1 = _unit_vec(100)
        e2 = _unit_vec(101)
        e3 = _unit_vec(102)

        # Create 3 confirmed tracks with 1, 2, and 4 views respectively
        bank.assign(
            [(10, 10, 70, 170), (200, 10, 260, 170), (400, 10, 460, 170)],
            torch.stack([e1, e2, e3]),
            torch,
            confs=[0.90, 0.90, 0.90],
        )
        bank._add_view(bank.refs[1], _blend(e2, _unit_vec(103), 0.70), torch, weight=0.9)
        for seed in (104, 105, 106):
            bank._add_view(bank.refs[2], _blend(e3, _unit_vec(seed), 0.65), torch, weight=0.8)

        queries = [
            _blend(e1, _unit_vec(110), 0.75),
            _blend(e2, _unit_vec(111), 0.60),
            _blend(e3, _unit_vec(112), 0.80),
            _unit_vec(113),
        ]
        mat = bank._app_sim_matrix(queries, bank.refs, torch)
        for qi, q in enumerate(queries):
            for ti, trk in enumerate(bank.refs):
                expected = bank._app_sim(q, trk)
                self.assertAlmostEqual(mat[qi][ti], expected, places=5)


if __name__ == "__main__":
    unittest.main()
