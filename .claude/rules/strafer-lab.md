---
paths:
  - "source/strafer_lab/**"
  - "source/strafer_shared/**"
---
# strafer_lab and strafer_shared

The sim area's code: the environments, training and export, the bridge, the harness. Read the module for
the part you change:

- `docs/context/env-composition-contract.md`: env cfgs are composed over axes, and golden hashes pin the
  contract a trained policy depends on.
- `docs/context/training-realism.md`: each training perturbation, its value per tier and its basis; a test
  pins its numbers and its line links.
- `docs/context/recurrent-policy-contract.md`: the depth policy's hidden state across training, export and
  inference.
- `docs/context/bridge-runtime-invariants.md`: the sim-in-the-loop bridge.
- `docs/context/path-planning-architecture.md`: the one shared grid planner.
- `docs/context/tools-and-scripts.md`: what already exists, before writing a new tool or script.

Gates, in this order:

1. `make test-lab-pure`, Kit-free (skill `kit-free-suite`).
2. A Kit suite through `$ISAACLAB -p source/strafer_lab/run_tests.py <suite>`, read from its JUnit XML
   (skill `kit-launch`).

Facts that each cost a slip:

- An Isaac Lab configclass copies every field, so two terms never share a runtime object; a mechanism two
  terms share lives on the env.
- Quaternions are xyzw (`isaaclab.utils.math`); one simulation context per process.
- A seeded statistical test at α 0.05 flips per random stream: give each test its own stream, set α for the
  number of draws, and state the test's power.
- Harness tests mock scene artifacts and never read `Assets/generated/`; a stand-in fixture asserts its own
  effect.
- A realism term names a real phenomenon and the data behind its value.
- A change that moves a composition golden re-freezes it in the same commit, its preimage diffed by field
  name (skill `refreeze-goldens`).
- Robot values come from `source/strafer_shared/strafer_shared/constants.py`, never literals; an empirical
  value carries its provenance. The constants are append-only across areas
  (`docs/context/ownership-boundaries.md`).
- Source names no conda env or venv and no transient reference (`docs/context/conventions.md`).
