"""pi-H3 and FastH3 V2: their recipes, and pi-H3's frames coming from its DWD head.

pi-H3 (Lakonik/pi-H3, ComfyUI through ComfyUI-piFlow) is an adapter on the pruned
fl2va checkpoint, sampled in 2 or 4 Euler steps on pi-Flow's schedule. Its DWD
adapters decode the frames inside the last step, so Pulse Render must take them
from the head and not run the VAE on a latent the adapter never trained for.
FastH3 8-Step V2 is FastVideo's t2va DMD student, on its own ladder at shift 10.
"""

import unittest

from comfyui_pulse_studio.constants import BRANCH_FL2VA, BRANCH_REF2VA
from comfyui_pulse_studio.fingerprint import (
    DWD_HEAD_KEY,
    describe_model_patches,
    dwd_head_present,
    patch_chain_summary,
    patch_fingerprint,
)
from comfyui_pulse_studio.recipes import (
    FASTH3_V2_8STEP_SIGMAS,
    PI_H3_2STEP_SIGMAS,
    PI_H3_4STEP_SIGMAS,
    RECIPE_CUSTOM,
    RECIPE_NAMES,
    make_recipe,
    recipe_problems,
    recipe_warnings,
)


def piflow_schedule(steps, max_raw_t, final_step_size_scale=0.6, shift=12.0):
    """ComfyUI-piFlow's get_piflow_schedule, on H3's flow shift (min_raw_t 0)."""
    end = max_raw_t * final_step_size_scale / (steps - 1 + final_step_size_scale)
    raw = [max_raw_t + (end - max_raw_t) * i / (steps - 1) for i in range(steps)]
    return [shift * t / (1 + (shift - 1) * t) for t in raw] + [0.0]


class ThePiH3Recipes(unittest.TestCase):

    def test_two_steps_are_pi_flows_schedule_at_max_raw_t_093(self):
        for got, want in zip(PI_H3_2STEP_SIGMAS, piflow_schedule(2, 0.93)):
            self.assertAlmostEqual(got, want, places=6)

    def test_four_steps_are_pi_flows_schedule_at_max_raw_t_096(self):
        for got, want in zip(PI_H3_4STEP_SIGMAS, piflow_schedule(4, 0.96)):
            self.assertAlmostEqual(got, want, places=6)

    def test_both_are_euler_at_cfg_one_and_their_step_count(self):
        for name, steps in (("pi_h3_2step", 2), ("pi_h3_4step", 4)):
            with self.subTest(recipe=name):
                r = make_recipe(name)
                self.assertEqual((r["steps"], r["sampler"], r["cfg"]), (steps, "euler", 1.0))
                self.assertEqual(len(r["sigmas"]), steps + 1)
                self.assertEqual(recipe_problems(r), [])

    def test_the_last_step_is_the_longest(self):
        # The DWD head decodes the frames inside the step that ends at 0.
        for sigmas in (PI_H3_2STEP_SIGMAS, PI_H3_4STEP_SIGMAS):
            gaps = [a - b for a, b in zip(sigmas, sigmas[1:])]
            self.assertEqual(max(gaps), gaps[-1])


class TheFastH3V2Recipe(unittest.TestCase):

    def test_is_the_trained_dmd_ladder_at_shift_10(self):
        rungs = (999, 874, 749, 624, 500, 375, 250, 125)
        want = [10.0 * (r / 1000.0) / (1 + 9.0 * (r / 1000.0)) for r in rungs] + [0.0]
        for got, value in zip(FASTH3_V2_8STEP_SIGMAS, want):
            self.assertAlmostEqual(got, value, places=6)

    def test_is_eight_euler_steps(self):
        r = make_recipe("fasth3_v2_8step")
        self.assertEqual((r["steps"], r["sampler"], r["cfg"]), (8, "euler", 1.0))
        self.assertEqual(recipe_problems(r), [])


class TheCombo(unittest.TestCase):

    def test_the_new_presets_are_offered_and_custom_stays_last(self):
        for name in ("pi_h3_2step", "pi_h3_4step", "fasth3_v2_8step"):
            self.assertIn(name, RECIPE_NAMES)
        self.assertEqual(RECIPE_NAMES[-1], RECIPE_CUSTOM)
        self.assertEqual(RECIPE_NAMES[:4], ("fasth3_omni_8step", "taomate_fl2va_3step",
                                            "hyperflow_8step", "pika_h3_flex_6step"))


class WhatIsWarned(unittest.TestCase):

    def test_pi_h3_with_its_adapter_on_fl2va_is_quiet(self):
        for name in ("pi_h3_2step", "pi_h3_4step"):
            with self.subTest(recipe=name):
                self.assertEqual(recipe_warnings(make_recipe(name),
                                                 {"lora": True, "dwd": True, "curve_form": True,
                                                  "sparse": True}, BRANCH_FL2VA), [])

    def test_pi_h3_without_an_adapter_names_the_file(self):
        notes = " ".join(recipe_warnings(make_recipe("pi_h3_4step"), {}, BRANCH_FL2VA))
        self.assertIn("no adapter", notes)
        self.assertIn("pi_h3_4step_dwd_adapter", notes)

    def test_pi_h3_on_ref2va_and_on_hyperflow(self):
        notes = " ".join(recipe_warnings(make_recipe("pi_h3_2step"),
                                         {"lora": True, "hyperflow": True}, BRANCH_REF2VA))
        self.assertIn("fl2va adapter", notes)
        self.assertIn("two different distillations", notes)

    def test_a_dwd_head_on_another_recipe(self):
        notes = " ".join(recipe_warnings(make_recipe("h3_base"), {"lora": True, "dwd": True},
                                         BRANCH_FL2VA))
        self.assertIn("pi-H3 DWD head", notes)

    def test_a_dwd_head_on_a_hand_written_schedule_is_left_alone(self):
        custom = make_recipe(RECIPE_CUSTOM, sampler="euler",
                             sigmas=", ".join(str(s) for s in PI_H3_2STEP_SIGMAS))
        self.assertEqual(recipe_warnings(custom, {"lora": True, "dwd": True}, BRANCH_FL2VA), [])

    def test_fasth3_v2_with_vsa_on_fl2va_is_quiet(self):
        self.assertEqual(recipe_warnings(make_recipe("fasth3_v2_8step"),
                                         {"vsa": True, "sparse": True, "curve_form": True},
                                         BRANCH_FL2VA), [])

    def test_fasth3_v2_on_ref2va_and_without_vsa(self):
        notes = " ".join(recipe_warnings(make_recipe("fasth3_v2_8step"), {}, BRANCH_REF2VA))
        self.assertIn("fasth3_omni_8step", notes)
        self.assertIn("80% sparsity", notes)


# ── the DWD head, as ComfyUI-piFlow installs it ─────────────────────────────

def run_blocks_and_decode(h, t_emb, mod_segments, layout, transformer_options):  # pragma: no cover
    return h


run_blocks_and_decode.__qualname__ = "patch_minimax_h3_dwd.<locals>.run_blocks_and_decode"
run_blocks_and_decode.__module__ = "ComfyUI-piFlow.modules.architectures.minimax_h3_dwd"


class StubPatcher:
    """The parts of a ModelPatcher the fingerprint and the DWD check read."""

    def __init__(self, dwd=False):
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.additional_models = {}
        if dwd:
            self.object_patches["diffusion_model._run_blocks"] = run_blocks_and_decode
            self.additional_models[DWD_HEAD_KEY] = [object()]

    def get_additional_models_with_key(self, key):
        return self.additional_models.get(key, [])


class TheDWDHead(unittest.TestCase):

    def test_is_found_where_comfyui_piflow_files_it(self):
        self.assertTrue(dwd_head_present(StubPatcher(dwd=True)))
        self.assertFalse(dwd_head_present(StubPatcher()))

    def test_is_never_an_error(self):
        class Raises:
            def get_additional_models_with_key(self, key):
                raise RuntimeError("boom")

        for junk in (None, object(), Raises()):
            self.assertFalse(dwd_head_present(junk))

    def test_moves_the_patch_fingerprint_and_reaches_the_report(self):
        with_head = describe_model_patches(StubPatcher(dwd=True))
        without = describe_model_patches(StubPatcher())
        self.assertTrue(with_head["dwd"]["present"])
        self.assertIn("object_patches.diffusion_model._run_blocks", with_head["dwd"]["evidence"])
        self.assertNotEqual(patch_fingerprint(with_head), patch_fingerprint(without))
        self.assertTrue(any(line.startswith("dwd") for line in patch_chain_summary(with_head)))

    def test_absent_leaves_every_other_descriptor_as_it_was(self):
        # Written only when present, like every pack recognised after the first table.
        self.assertNotIn("dwd", describe_model_patches(StubPatcher()))


if __name__ == "__main__":
    unittest.main()
