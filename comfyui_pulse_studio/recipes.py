"""Sampling recipes: the steps, sampler, schedule and guidance one checkpoint wants.

Until these existed a PulseSlate wrote one set of sampler widgets into every
window of the film. That was fine while every window sampled the same checkpoint,
and it stopped being fine when the distilled ones arrived, because they do not
agree with each other:

  * FastH3-Omni (a pruned ref2va PDD student) wants 8 Euler steps on the
    `simple` schedule, and VSA attention at 10% keep -- its 32 output heads are
    chosen from the sampler's own sigmas, so the schedule is part of the model.
  * TaoMate (a LoRA on the full fl2va checkpoint) wants 3 Euler steps on a
    hand-written schedule -- states 0/16/33/49 of a 50-step shift-12 one.
  * HyperFlow wants exactly its own 8-step grid, which its pack registers as the
    `hyperflow` scheduler.
  * Pika H3 Flex (a LoRA per branch) wants 6 steps on its own schedule with fresh
    noise between them -- ComfyUI's `lcm` sampler, not Euler.
  * pi-H3 (an adapter on the pruned fl2va checkpoint) wants 2 or 4 Euler steps on
    pi-Flow's schedule, and its DWD adapters decode the video themselves at the
    last step -- Pulse Render skips the VAE decode for them.
  * FastH3 8-Step V2 (a pruned t2va DMD student) wants its trained eight-rung
    ladder at its own video shift of 10, not H3's 12.

A film that opens on FastH3-Omni and carries on in TaoMate needs two of those at
once. A recipe is one of them, and PulseSlate takes one per branch.

Every number here was read from the model's own release, not inferred:

  * FastH3-Omni: `fastvideo_inference.json` in FastVideo/FastVideo-FastH3-Omni-8-
    Step-V1 (8 steps, guidance 1.0), and the official ComfyUI template
    `video_fasth3_ominiref_r2v.json` (euler, simple, 8, VSA keep 10).
  * TaoMate: the schedule its `infer.py` keeps, also what the community ComfyUI
    conversions ship with -- `1.0, 0.961165, 0.853333, 0.0`.
  * HyperFlow: the `hyperflow_sigmas` header of the released adapter, served by
    ComfyUI-HyperFlow's scheduler, which refuses anything but 8 steps.
  * Pika H3 Flex: the README of Pika-Labs/Pika-H3-Flex (timestep knots
    1000/750/500/250/100/40/0 at shift 12, "with fresh intermediate noise", and
    "generic six-step Euler sampling is not equivalent"), and Comfy-Org's Pika
    templates, which sample `lcm` on those knots shifted: the sigmas below.
  * pi-H3: ComfyUI-piFlow's `pi-Flow Scheduler` as its pi-H3 workflows set it
    (Lakonik/pi-H3) -- raw t from `max_raw_t` (0.93 at 2 steps, 0.96 at 4) down
    to a last step 0.6 the size of the others, each mapped to a sigma by H3's
    video shift 12 -- sampled with Euler on SamplerCustomAdvanced.
  * FastH3 V2: FastVideo's `basic_fasth3_8step.py` -- DMD rungs
    999/874/749/624/500/375/250/125 at video/audio shifts 10/3, VSA at 80%
    sparsity -- stepped with Euler, as FastVideo's H3 pipeline steps it.

Pure stdlib -- the node layer reads the model's traits (it needs torch for that)
and this module only decides what they mean.
"""

from .constants import BRANCH_FL2VA, BRANCH_REF2VA

__all__ = [
    "RECIPE_PRESETS",
    "RECIPE_NAMES",
    "RECIPE_CUSTOM",
    "PIKA_FLEX_6STEP_SIGMAS",
    "PI_H3_2STEP_SIGMAS",
    "PI_H3_4STEP_SIGMAS",
    "FASTH3_V2_8STEP_SIGMAS",
    "TAOMATE_3STEP_SIGMAS",
    "RecipeError",
    "make_recipe",
    "parse_sigmas",
    "recipe_problems",
    "recipe_warnings",
    "sampling_for_branch",
]

#: The three intervals TaoMate's FL2VA LoRA was trained to take.
TAOMATE_3STEP_SIGMAS = (1.0, 0.961165, 0.853333, 0.0)

#: Pika H3 Flex's six intervals: timesteps 1000/750/500/250/100/40/0 under H3's
#: shift 12. Sampled with `lcm` -- a fresh noise draw at every step, as Pika's own
#: sampler does -- because Euler on the same sigmas is a different sampler.
PIKA_FLEX_6STEP_SIGMAS = (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0)

#: pi-H3's two schedules, what ComfyUI-piFlow's `pi-Flow Scheduler` computes on H3:
#: raw t = linspace(max_raw_t, max_raw_t * 0.6 / (steps - 1 + 0.6), steps), with
#: max_raw_t 0.93 at 2 steps and 0.96 at 4, each mapped to 12 t / (1 + 11 t) by
#: H3's video shift 12, then 0. Euler steps them. A DWD adapter decodes the frames
#: inside the step that ends at 0, which is why that step is the longest.
PI_H3_2STEP_SIGMAS = (0.993767, 0.86534, 0.0)
PI_H3_4STEP_SIGMAS = (0.99654, 0.964451, 0.899297, 0.695652, 0.0)

#: FastH3 8-Step V2's trained ladder: DMD rungs 999/874/749/624/500/375/250/125
#: under its own video shift 10 -- 10 t / (1 + 9 t) -- then 0. Euler steps them,
#: as FastVideo's H3 pipeline does. The slate's shift_video must be 10 too: H3
#: derives each window's audio schedule from the video one through that shift.
FASTH3_V2_8STEP_SIGMAS = (0.9999, 0.985788, 0.967575, 0.943168, 0.909091, 0.857143,
                          0.769231, 0.588235, 0.0)

RECIPE_CUSTOM = "custom"

#: Name -> settings. Order is the order of the PulseRecipe combo.
RECIPE_PRESETS = {
    "fasth3_omni_8step": {
        "steps": 8, "sampler": "euler", "scheduler": "simple", "cfg": 1.0, "sigmas": None,
        "branch": BRANCH_REF2VA,
        "about": "FastH3-Omni 8-step (ref2va). Patch the model with Model Attention "
                 "Backend -> Model Sparse Attention (vsa, keep 10, exact_kv_and_rows).",
    },
    "taomate_fl2va_3step": {
        "steps": 3, "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
        "sigmas": list(TAOMATE_3STEP_SIGMAS), "branch": BRANCH_FL2VA,
        "about": "TaoMate FL2VA 3-step: the full fl2va checkpoint with the TaoMate "
                 "LoRA at 1.0, on its own three-interval schedule.",
    },
    "hyperflow_8step": {
        "steps": 8, "sampler": "euler", "scheduler": "hyperflow", "cfg": 1.0, "sigmas": None,
        "branch": None,
        "about": "HyperFlow 8-step, on either branch. Needs the ComfyUI-HyperFlow pack "
                 "and its LoRA loader on the (non-pruned) model.",
    },
    "pika_h3_flex_6step": {
        "steps": 6, "sampler": "lcm", "scheduler": "simple", "cfg": 1.0,
        "sigmas": list(PIKA_FLEX_6STEP_SIGMAS), "branch": None,
        "about": "Pika H3 Flex 6-step, on either branch: the Pika ref2va or fl2va LoRA "
                 "at 1.0 on the matching checkpoint (the pruned ones are fine -- the LoRA "
                 "patches attention and MLP only), lcm on its own six-interval schedule.",
    },
    "pi_h3_2step": {
        "steps": 2, "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
        "sigmas": list(PI_H3_2STEP_SIGMAS), "branch": BRANCH_FL2VA,
        "about": "pi-H3 2-step: the pruned fl2va checkpoint with pi-H3's 2-step adapter "
                 "(ComfyUI-piFlow's Load LakonLab Adapter at 1.0), Euler on pi-Flow's "
                 "schedule. A DWD adapter decodes the video at the last step: no VAE decode.",
    },
    "pi_h3_4step": {
        "steps": 4, "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
        "sigmas": list(PI_H3_4STEP_SIGMAS), "branch": BRANCH_FL2VA,
        "about": "pi-H3 4-step: as pi_h3_2step with pi-H3's 4-step adapter -- the "
                 "authors' best-quality setting, twice the denoising time.",
    },
    "fasth3_v2_8step": {
        "steps": 8, "sampler": "euler", "scheduler": "simple", "cfg": 1.0,
        "sigmas": list(FASTH3_V2_8STEP_SIGMAS), "branch": BRANCH_FL2VA,
        "about": "FastH3 8-Step V2 (FastVideo's pruned t2va DMD student): its trained "
                 "eight-rung ladder at video shift 10 -- set the slate's shift_video to 10 "
                 "-- with Model Sparse Attention (vsa, keep 20) on the model.",
    },
    "h3_base": {
        "steps": 20, "sampler": "res_multistep", "scheduler": "simple", "cfg": 1.0,
        "sigmas": None, "branch": None,
        "about": "The undistilled checkpoints, at PulseSlate's own defaults.",
    },
}
RECIPE_NAMES = tuple(RECIPE_PRESETS) + (RECIPE_CUSTOM,)


class RecipeError(ValueError):
    """A recipe that cannot be sampled as written."""


def parse_sigmas(text):
    """A comma- or space-separated sigma list, or None for an empty one.

    Raises RecipeError on anything that is not a number, rather than sampling a
    schedule that silently dropped a value.
    """
    raw = (text or "").replace(",", " ").split()
    if not raw:
        return None
    values = []
    for item in raw:
        try:
            values.append(float(item))
        except ValueError:
            raise RecipeError("sigma %r is not a number" % (item,))
    return values


def make_recipe(name, steps=20, sampler="res_multistep", scheduler="simple", cfg=1.0,
                sigmas=""):
    """The recipe dict PulseRecipe emits. A preset ignores the custom widgets."""
    if name in RECIPE_PRESETS:
        preset = RECIPE_PRESETS[name]
        recipe = {k: preset[k] for k in ("steps", "sampler", "scheduler", "cfg")}
        recipe["sigmas"] = list(preset["sigmas"]) if preset["sigmas"] else None
    elif name == RECIPE_CUSTOM:
        recipe = {"steps": int(steps), "sampler": sampler, "scheduler": scheduler,
                  "cfg": float(cfg), "sigmas": parse_sigmas(sigmas)}
    else:
        raise RecipeError("recipe must be one of %s, got %r" % (", ".join(RECIPE_NAMES), name))
    recipe["name"] = name
    if recipe["sigmas"]:
        # A hand-written schedule fixes the step count; the widget cannot disagree.
        recipe["steps"] = len(recipe["sigmas"]) - 1
    return recipe


def recipe_problems(recipe):
    """Why this recipe cannot be sampled at all. Fatal, so caught at compile time.

    Every one of these used to surface as an exception inside the first window's
    sampler -- after the text encoder, the checkpoint and the references had all
    loaded, and after a dry run had said everything was fine.
    """
    problems = []
    label = recipe.get("name") or "sampler settings"
    sigmas = recipe.get("sigmas")
    if sigmas:
        if len(sigmas) < 2:
            problems.append("%s: a sigma schedule needs at least two values" % label)
        elif any(b > a for a, b in zip(sigmas, sigmas[1:])):
            problems.append("%s: sigmas must run downward, got %s"
                            % (label, ", ".join("%g" % v for v in sigmas)))
        elif abs(sigmas[-1]) > 1e-9:
            problems.append("%s: the last sigma must be 0, got %g -- the sampler would "
                            "stop with noise still in the frame" % (label, sigmas[-1]))
        elif sigmas[0] > 1.0 + 1e-6:
            problems.append("%s: a flow model's first sigma is at most 1.0, got %g"
                            % (label, sigmas[0]))
    elif recipe.get("scheduler") == "hyperflow" and int(recipe.get("steps") or 0) != 8:
        problems.append(
            "%s: the hyperflow schedule is HyperFlow's fixed 8-step grid, so steps "
            "must be 8 (got %s)" % (label, recipe.get("steps")))
    if int(recipe.get("steps") or 0) < 1:
        problems.append("%s: steps must be at least 1" % label)
    return problems


def recipe_warnings(recipe, traits, branch):
    """What is off-recipe for this checkpoint. Warnings, never fatal.

    `traits` is what the node layer read off the model: `pdd_heads` (FastH3's
    stacked output heads), `curve_form` (a pruned checkpoint), `vsa` / `sparse`
    (core's sparse attention), `hyperflow` (its adapter), `lora` (any weight
    patch), `dwd` (a pi-H3 DWD head). Missing keys read as "not detected".
    """
    traits = traits or {}
    out = []
    label = "%s (%s)" % (recipe.get("name") or "sampler settings", branch)
    scheduler = recipe.get("scheduler")
    pdd = int(traits.get("pdd_heads") or 1) > 1

    if pdd:
        if int(recipe.get("steps") or 0) != 8 or recipe.get("sampler") != "euler":
            out.append(
                "%s: this checkpoint has %d stacked PDD output heads -- it is a "
                "FastH3 student, distilled for 8 Euler steps -- and is being sampled "
                "at %s steps with %s. Use the fasth3_omni_8step recipe."
                % (label, int(traits["pdd_heads"]), recipe.get("steps"),
                   recipe.get("sampler")))
        if not traits.get("vsa"):
            out.append(
                "%s: FastH3-Omni was distilled with VSA attention at 10%% keep, and no "
                "Model Sparse Attention (vsa) patch was found on it. Dense attention "
                "is off-recipe and slower: chain Model Attention Backend -> Model "
                "Sparse Attention (vsa, keep 10) before PulseSlate." % label)
    if scheduler == "hyperflow" and not traits.get("hyperflow"):
        out.append(
            "%s: the hyperflow schedule is set, but no HyperFlow adapter was found on "
            "the model. Its 8-step grid is only right for a model HyperFlow patched -- "
            "load the LoRA with HyperFlow LoRA Loader." % label)
    if traits.get("hyperflow") and scheduler != "hyperflow" and not recipe.get("sigmas"):
        out.append(
            "%s: the model carries HyperFlow, which is trained for its own 8-step "
            "grid, but the schedule is %r. Use the hyperflow_8step recipe."
            % (label, scheduler))
    if traits.get("hyperflow") and traits.get("curve_form"):
        out.append(
            "%s: HyperFlow is on a pruned (curve-form) checkpoint, which it was not "
            "trained against. Use the non-pruned checkpoints." % label)
    if recipe.get("name") == "taomate_fl2va_3step" and not traits.get("lora"):
        out.append(
            "%s: TaoMate's 3-step schedule is set, but no LoRA was found on the "
            "model. Without the TaoMate adapter three steps leave the frame "
            "unfinished -- load it with LoraLoaderModelOnly at 1.0." % label)
    if recipe.get("name") == "taomate_fl2va_3step" and branch != BRANCH_FL2VA:
        out.append(
            "%s: TaoMate is an fl2va LoRA, and this recipe is on the %s branch."
            % (label, branch))
    if recipe.get("name") == "fasth3_omni_8step" and branch != BRANCH_REF2VA:
        out.append(
            "%s: FastH3-Omni is a ref2va checkpoint, and this recipe is on the %s "
            "branch." % (label, branch))
    if recipe.get("name") == "pika_h3_flex_6step" and not traits.get("lora"):
        out.append(
            "%s: Pika H3 Flex's 6-step schedule is set, but no LoRA was found on the "
            "model. Without the Pika adapter six lcm steps leave the frame unfinished "
            "-- load pika_h3_flex_ref2va (reference windows) or pika_h3_flex_fl2va "
            "(First/Last-Frame and text-to-video windows) with LoraLoaderModelOnly at "
            "1.0." % label)
    if recipe.get("name") == "pika_h3_flex_6step" and traits.get("hyperflow"):
        out.append(
            "%s: the model carries HyperFlow and the recipe is Pika H3 Flex's. They are "
            "two different distillations of H3, each trained on its own schedule; load "
            "one of them, not both." % label)
    pi_h3 = str(recipe.get("name") or "").startswith("pi_h3_")
    if pi_h3 and not traits.get("lora"):
        out.append(
            "%s: pi-H3's %s-step schedule is set, but no adapter was found on the model. "
            "Without it %s steps leave the frame unfinished -- load "
            "pi_h3_%sstep_dwd_adapter with ComfyUI-piFlow's Load LakonLab Adapter at 1.0."
            % (label, recipe.get("steps"), recipe.get("steps"), recipe.get("steps")))
    if pi_h3 and branch != BRANCH_FL2VA:
        out.append(
            "%s: pi-H3 is an fl2va adapter (text, first and last frame), and this recipe "
            "is on the %s branch." % (label, branch))
    if pi_h3 and traits.get("hyperflow"):
        out.append(
            "%s: the model carries HyperFlow and the recipe is pi-H3's. They are two "
            "different distillations of H3; load one of them, not both." % label)
    if traits.get("dwd") and not pi_h3 and not (
            recipe.get("name") == RECIPE_CUSTOM and recipe.get("sigmas")):
        out.append(
            "%s: the model carries a pi-H3 DWD head, which decodes the frames at the last "
            "step of a 2- or 4-step pi-H3 schedule, and the recipe is %r. Use pi_h3_2step "
            "or pi_h3_4step, the one that matches the adapter."
            % (label, recipe.get("name") or "the slate's widgets"))
    if recipe.get("name") == "fasth3_v2_8step" and branch != BRANCH_FL2VA:
        out.append(
            "%s: FastH3 V2 is a text-to-video student of the fl2va checkpoint, and this "
            "recipe is on the %s branch. For references use FastH3-Omni "
            "(fasth3_omni_8step)." % (label, branch))
    if recipe.get("name") == "fasth3_v2_8step" and not traits.get("vsa"):
        out.append(
            "%s: FastH3 V2 was distilled with VSA attention at 80%% sparsity, and no Model "
            "Sparse Attention (vsa) patch was found on it. Chain Model Attention Backend -> "
            "Model Sparse Attention (vsa, keep 20) before PulseSlate." % label)
    return out


def sampling_for_branch(branch, slate, recipe=None, recipe_fl2va=None):
    """The settings one window samples with.

    fl2va windows take `recipe_fl2va`, then `recipe`, then the slate's widgets;
    ref2va windows take `recipe`, then the widgets. Falling back to `recipe` on
    fl2va is what a film on one model family wants -- HyperFlow on both
    checkpoints is one recipe, wired once.
    """
    chosen = (recipe_fl2va or recipe) if branch == BRANCH_FL2VA else recipe
    if not chosen:
        return dict(slate, sigmas=None, name=None)
    return dict(chosen)
