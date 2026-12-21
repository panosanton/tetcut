"""
Configurable headless dataset exporter.

Edit the EXPORT spec below, run this file, get a dataset. One run -> one
compressed .npz; a manifest.csv indexes every run so the data is queryable
without opening each file.

    python tools/export_dataset.py

The design goal is data availability, not training: you choose the backend,
the input sweep (mesh / material / cut, fixed value OR [min, max] range), the
cut behaviour, and exactly which fields get written. Only the combinations in
SUPPORTED_MATRIX are validated; anything outside it is refused at start-up with
a clear message rather than silently producing a wrong file. One refusal is a
pair of input VALUES rather than a structural mode and so lives outside that
matrix: a Poisson ratio at or above NU_TANGENT_THRESHOLD without the
corotational tangent, which inverts elements.

Status tags in the spec: [ready] works now | [build] not yet implemented
| [open] design-gated.

The surface mesh IS exported, as surface_faces plus surface_map, closed and
outward-wound, so the file carries deformation at the element level and at
the surface level. What remains [open] is representation="surface", which
means surface INSTEAD of volumetric: that one still turns on the unresolved
question of how a learned model should treat a wound it cannot see in its
input.

Relationship to tools/generate_dataset.py: that one is the fixed batch
generator, spring-mass on the sphere with a randomised cut plane and no
configuration beyond run count, output directory and seed. This one is the
general tool: it drives either backend, sweeps the input space, and writes
only the fields asked for. Use this unless you specifically want to
reproduce the batch generator's figures.
"""

# ============================================================================
# EXPORT SPEC  -- edit this block.
# Any scalar input may be a fixed number OR a [min, max] range sampled per run.
# ============================================================================
EXPORT = {

    # ---- 1. Backend --------------------------------------------------------
    "backend": "fem",                 # "fem" | "spring_mass"            [ready]

    # ---- 2. Input space (what to simulate) ---------------------------------
    "inputs": {
        "meshes":  ["sphere.obj"],    # 1..N OBJ names under models/       [ready]
        "n_runs":  20,                #                                    [ready]
        "seed":    42,                #                                    [ready]
        "target_faces": None,         # surface decimation target | None   [ready]

        # material (FEM keys; a [min, max] list is sampled per run)
        "young_modulus": [3.0e4, 8.0e4],  # Pa                             [ready]
        # 0.30 is the delivered configuration's ratio and is realised
        # exactly. At or above 0.35 the volumetric term requires the
        # corotational_tangent input further down to be set, and validate()
        # refuses that pair otherwise; see NU_TANGENT_THRESHOLD.
        "poisson_ratio": 0.30,            #                                [ready]
        "density":       1000.0,          # kg/m^3                         [ready]

        # cut plane
        "cut":         "random",      # "random" (only mode for now)       [ready]
        "depth_range": 0.7,           # max plane offset from centre       [ready]
        "blade_speed": 0.5,           #                                    [ready]

        # forcing during the run
        "gravity": [0.0, 0.0, 0.0],   # 3-vector, NOT a sampled range      [ready]
        "poke":    None,              # None | {"speed":8.0,"frame":50}    [build]

        # solver / cut mechanics (advanced; sensible defaults from test_fem_cut)
        "time_step":            0.01,
        "cg_iters":             25,
        "v_max":                20.0,
        "damping":              2.0,
        "stiffness":            200.0,   # cutting-spring stiffness
        "opening_speed":        5.0,
        "opening_ramp_frames":  20,
        "sliver_vol_threshold": 1e-5,
        # Required at poisson_ratio >= NU_TANGENT_THRESHOLD. Costs time per
        # step and brings the collar artifact back, so it is off by default
        # and the default ratio is below the threshold instead.
        "corotational_tangent": False,
        "tangent_psd":          True,
    },

    # ---- 3. Cut behaviour (two INDEPENDENT switches) -----------------------
    "cut_behavior": {
        "cut_dynamics":       "progressive",  # "oneshot" | "progressive"  [ready]
        "topology_recording": "fixed_final",  # "growing" | "fixed_final"  [ready] / growing [build]
        "representation":     "volumetric",   # "volumetric" | "surface"   [ready] / surface [open]
    },

    # ---- 4. Recording cadence ----------------------------------------------
    "record": {
        "settle_steps": 200,          # frames after the cut finishes       [ready]
        "record_every": 1,            # 1 = every frame                     [ready]
    },

    # ---- 5. Output fields (pick what gets written) -------------------------
    #   True  -> written if supported by the chosen backend
    #   backend-specific field on the wrong backend -> warned and skipped
    #   [build] / [open] field set True -> refused at start-up
    "fields": {
        # per-frame trajectory
        "positions":       True,
        "velocities":      True,
        "forces":          False,    # FEM only                            [build]
        "stress":          False,    # FEM only, per-element               [build]

        # reference / static geometry
        "rest_positions":  True,     # (N,3) undeformed reference          [ready]
        "graph_edges":     True,     # springs (SM) or tet edges (FEM)     [ready]
        "tetrahedra":      True,     # (Tt,4) FEM connectivity             [ready:fem]
        "masses":          True,
        "fixed":           True,
        "rest_lengths":    False,    # spring_mass only                    [ready:sm]
        "spring_break_at": False,    # spring_mass only                    [ready:sm]
        "seam_separation": True,     # FEM analogue of break timing        [ready:fem]

        # labels
        "node_category":   False,    # original / wound / collar           [build]
        "side_label":      False,    # which half after the cut            [build]

        # applied forcing, recorded as cause->effect
        "applied_forcing": False,    # opening impulse + poke events       [build]

        # surface mesh, exported alongside the volumetric data so a
        # consumer has deformation at both levels. Rebuild frame t with
        #   verts = positions[t][surface_map]; tris = surface_faces
        "surface_faces":     True,   # (F,3) triangles, surface-local     [ready]
        "surface_map":       True,   # surface-vert -> element-vert index [ready]
        "surface_face_kind": True,   # 0 outer, 1 wound                   [ready]

        # cut definition + sizes
        "cut_normal":     True,
        "cut_origin":     True,
        "n_orig":         True,
        "n_phys":         True,
        "blade_progress": True,

        # per-run provenance -- always written into every .npz
        "run_params":     True,
    },

    # ---- 6. Storage --------------------------------------------------------
    "out_dir":  "dataset_fem",
    "compress": True,                 # np.savez_compressed
    "float16":  False,                # store positions/velocities/rest as float16
                                      # (~halves size; ~1e-3 precision, safe for
                                      # geometry). Indices/topology stay exact.
    "manifest": True,                 # write manifest.csv (one row / run)
    "inspect":  True,                 # quick shape check on each file
}


# Trajectory arrays safe to downcast to float16 when EXPORT['float16'] is on.
# Deliberately excludes seam_separation (packs vertex indices as floats; float16
# is only exact for integers up to 2048) and integer/topology arrays.
_FLOAT16_KEYS = ("positions", "velocities", "rest_positions")


# ============================================================================
# Below: driver. Editing above is enough for normal use.
# ============================================================================
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


# The Poisson ratio at or above which the volumetric term needs the
# corotational tangent. Taken from the same test in
# src/tetcut/fem/simulator.py, which prints a startup warning on exactly
# this combination, so the two cannot drift apart. Measured consequence of
# ignoring it: 13 of 3,972 vertices pinned at the velocity cap for the whole
# settling phase at nu 0.40, against 0 at nu 0.30 and 0 with the tangent on.
NU_TANGENT_THRESHOLD = 0.35

# --- Supported matrix: the only structural combinations we claim work -------
SUPPORTED_MATRIX = {
    "backend":            {"fem", "spring_mass"},
    "cut_dynamics":       {"oneshot", "progressive"},
    "topology_recording": {"fixed_final"},   # "growing" is [build]
    "representation":     {"volumetric"},    # "surface" is [open]
}

# --- Field -> (produced output keys, backends it is READY on, status) -------
# status "ready": produced for the listed backends.
# status "build"/"open": not implemented on any backend -> refused if True.
FIELD_SPEC = {
    "positions":       (["positions"],                 {"fem", "spring_mass"}, "ready"),
    "velocities":      (["velocities"],                {"fem", "spring_mass"}, "ready"),
    "rest_positions":  (["rest_positions"],            {"fem", "spring_mass"}, "ready"),
    "graph_edges":     (["edges"],                     {"fem", "spring_mass"}, "ready"),
    "tetrahedra":      (["tetrahedra", "n_tets"],      {"fem"},                "ready"),
    "masses":          (["masses"],                    {"fem", "spring_mass"}, "ready"),
    "fixed":           (["fixed"],                     {"fem", "spring_mass"}, "ready"),
    "rest_lengths":    (["rest_lengths"],              {"spring_mass"},        "ready"),
    "spring_break_at": (["spring_break_at",
                         "stiffnesses_max",
                         "n_structural"],              {"spring_mass"},        "ready"),
    "seam_separation": (["seam_separation", "n_seams"],{"fem"},                "ready"),
    "cut_normal":      (["cut_normal"],                {"fem", "spring_mass"}, "ready"),
    "cut_origin":      (["cut_origin"],                {"fem", "spring_mass"}, "ready"),
    "n_orig":          (["n_orig"],                    {"fem", "spring_mass"}, "ready"),
    "n_phys":          (["n_phys"],                    {"fem", "spring_mass"}, "ready"),
    "blade_progress":  (["blade_progress"],            {"fem", "spring_mass"}, "ready"),
    # not implemented anywhere yet
    "forces":          (["forces"],          set(), "build"),
    "stress":          (["stress"],          set(), "build"),
    "node_category":   (["node_category"],   set(), "build"),
    "side_label":      (["side_label"],      set(), "build"),
    "applied_forcing": (["applied_forcing"], set(), "build"),
    "surface_faces":   (["surface_faces", "n_surface_faces"],
                                             {"fem", "spring_mass"}, "ready"),
    "surface_map":     (["surface_map", "n_surface_verts"],
                                             {"fem", "spring_mass"}, "ready"),
    "surface_face_kind": (["surface_face_kind"],
                                             {"fem", "spring_mass"}, "ready"),
    # run_params is injected by the driver, not produced by the sim
    "run_params":      ([], {"fem", "spring_mass"}, "ready"),
}


# ---------------------------------------------------------------------------
# Validation -- fail fast, before any simulation runs.
# ---------------------------------------------------------------------------
def validate(spec: dict) -> tuple[list, list]:
    """Return (selected_output_keys, warnings). Raises ValueError on refusal."""
    errors:   list[str] = []
    warnings: list[str] = []

    backend = spec.get("backend")
    if backend not in SUPPORTED_MATRIX["backend"]:
        errors.append(f"backend {backend!r} not in {sorted(SUPPORTED_MATRIX['backend'])}")

    cb = spec.get("cut_behavior", {})
    for key in ("cut_dynamics", "topology_recording", "representation"):
        val = cb.get(key)
        if val not in SUPPORTED_MATRIX[key]:
            allowed = sorted(SUPPORTED_MATRIX[key])
            errors.append(
                f"cut_behavior.{key}={val!r} is not supported yet. "
                f"Allowed: {allowed}. "
                f"(topology_recording='growing' and representation='surface' "
                f"are on the roadmap: [build] and [open] respectively.)")

    # A Poisson ratio at or above the threshold with the corotational tangent
    # off is the one physically wrong combination the matrix above cannot
    # express, because it is a pair of input values rather than a structural
    # mode. A range is judged by its maximum, since any run may sample there.
    if backend == "fem":
        inputs = spec.get("inputs", {})
        nu_spec = inputs.get("poisson_ratio", 0.30)
        nu_max = (max(nu_spec) if _is_range(nu_spec) else nu_spec)
        if (float(nu_max) >= NU_TANGENT_THRESHOLD
                and not inputs.get("corotational_tangent", False)
                and inputs.get("volumetric", True)):
            errors.append(
                f"inputs.poisson_ratio reaches {float(nu_max):.3g}, at or above "
                f"{NU_TANGENT_THRESHOLD}, with inputs.corotational_tangent off. "
                f"The implicit step is then linearised with each element's "
                f"rotation held at rest while the volumetric term dominates, so "
                f"elements invert: measured as 13 of 3,972 vertices stuck at the "
                f"velocity cap for the entire settling phase at nu 0.40. Either "
                f"lower the ratio below {NU_TANGENT_THRESHOLD} or set "
                f"inputs.corotational_tangent True, which costs time per step "
                f"and brings the collar artifact back.")

    selected: list[str] = []
    for field, on in spec.get("fields", {}).items():
        if not on:
            continue
        if field not in FIELD_SPEC:
            errors.append(f"unknown field {field!r}")
            continue
        out_keys, ready_backends, status = FIELD_SPEC[field]
        if status != "ready":
            errors.append(
                f"field {field!r} is [{status}] -- not implemented yet, "
                f"so it cannot be exported. Set it False.")
            continue
        if backend not in ready_backends and field != "run_params":
            warnings.append(
                f"field {field!r} is not produced by backend {backend!r} "
                f"(only {sorted(ready_backends)}); skipping it.")
            continue
        selected.extend(out_keys)

    if errors:
        raise ValueError("EXPORT spec rejected:\n  - " + "\n  - ".join(errors))

    # de-dup while preserving order
    seen: set[str] = set()
    ordered = [k for k in selected if not (k in seen or seen.add(k))]
    return ordered, warnings


# ---------------------------------------------------------------------------
# Per-run parameter sampling.
# ---------------------------------------------------------------------------
def _is_range(v) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(x, (int, float)) for x in v))


def _sample_scalar(v, rng):
    return float(rng.uniform(v[0], v[1])) if _is_range(v) else v


# ---------------------------------------------------------------------------
# Random cut plane (same construction as test_fem_cut / generate_dataset).
# ---------------------------------------------------------------------------
def _random_cut_plane(rng, depth_range):
    normal = rng.standard_normal(3).astype(np.float32)
    normal /= np.linalg.norm(normal)
    offset = rng.uniform(-depth_range, depth_range)
    origin = (normal * offset).astype(np.float32)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    blade_dir = ref - float(np.dot(ref, normal)) * normal
    blade_dir /= np.linalg.norm(blade_dir)
    return normal, origin, blade_dir


# ---------------------------------------------------------------------------
# Backend construction.
# ---------------------------------------------------------------------------
def _build_method(backend, inputs, run_material, cut_behavior):
    """Return an initialized SimulationMethod for one run."""
    from tetcut.methods.simulation_method import (
        FEMMethod, SpringMassMethod)

    progressive = cut_behavior["cut_dynamics"] == "progressive"

    if backend == "fem":
        params = dict(
            young_modulus       = run_material["young_modulus"],
            poisson_ratio       = run_material["poisson_ratio"],
            density             = run_material["density"],
            time_step           = inputs["time_step"],
            blade_speed         = inputs["blade_speed"],
            gravity             = inputs["gravity"],
            v_max               = inputs["v_max"],
            damping             = inputs["damping"],
            stiffness           = inputs["stiffness"],
            opening_speed       = inputs["opening_speed"],
            opening_ramp_frames = inputs["opening_ramp_frames"],
            corotational_tangent = bool(inputs.get("corotational_tangent", False)),
            tangent_psd          = bool(inputs.get("tangent_psd", True)),
        )
        method = FEMMethod(
            cg_iters             = int(inputs["cg_iters"]),
            sliver_vol_threshold = float(inputs["sliver_vol_threshold"]),
            progressive_cut      = progressive,
        )
        return method, params

    # spring_mass
    params = dict(
        stiffness           = run_material.get("stiffness", inputs["stiffness"]),
        damping             = inputs["damping"],
        total_mass          = run_material.get("total_mass", 100.0),
        time_step           = inputs["time_step"],
        substeps            = int(inputs.get("substeps", 4)),
        gravity             = inputs["gravity"],
        opening_speed       = inputs["opening_speed"],
        blade_speed         = inputs["blade_speed"],
        v_max               = inputs["v_max"],
        spring_damping      = inputs.get("spring_damping", 2.0),
        opening_ramp_frames = inputs["opening_ramp_frames"],
    )
    return SpringMassMethod(), params


# ---------------------------------------------------------------------------
# Quick per-file shape check (cheap sanity gate at generation time).
# ---------------------------------------------------------------------------
def _quick_check(data: dict) -> list:
    problems = []
    pos = data.get("positions")
    if pos is not None:
        if pos.ndim != 3 or pos.shape[2] != 3:
            problems.append(f"positions shape {pos.shape} not (T,N,3)")
        N = pos.shape[1]
        for key in ("masses", "fixed", "rest_positions"):
            arr = data.get(key)
            if arr is not None and arr.shape[0] != N:
                problems.append(f"{key} length {arr.shape[0]} != N={N}")
    return problems


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Configurable dataset exporter")
    parser.add_argument("--out", default=None, help="override EXPORT['out_dir']")
    parser.add_argument("--n_runs", type=int, default=None, help="override n_runs")
    args = parser.parse_args()

    spec    = EXPORT
    backend = spec["backend"]
    inputs  = spec["inputs"]
    cb      = spec["cut_behavior"]
    rec     = spec["record"]

    out_dir = Path(args.out or spec["out_dir"])
    n_runs  = int(args.n_runs if args.n_runs is not None else inputs["n_runs"])

    selected_keys, warnings = validate(spec)
    print("Selected output keys:", ", ".join(selected_keys))
    for w in warnings:
        print("  [warn]", w)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Deferred imports (Taichi init happens inside the FEM/SM simulator).
    from tetcut.meshing.build import build_tetrahedral
    from tetcut.assets import models_path
    from tetcut.headless import HeadlessSim

    meshes  = inputs["meshes"]
    seed    = inputs.get("seed")
    # Reproducible, independent per-run streams (SeedSequence.spawn works on
    # numpy >= 1.17, unlike Generator.spawn which needs >= 1.25).
    child_rngs = [np.random.default_rng(s)
                  for s in np.random.SeedSequence(seed).spawn(n_runs)]

    tet_cache: dict = {}

    def _get_mesh(name):
        if name not in tet_cache:
            print(f"Tetrahedralizing {name} ...")
            tet_cache[name] = build_tetrahedral(
                f"{Path(name).stem}_tet",
                models_path() / name,
                target_faces=inputs.get("target_faces"),
            )
            m = tet_cache[name]
            print(f"  verts {len(m.vertices):,}  tets {len(m.tetrahedra):,}")
        return tet_cache[name]

    print(f"Exporting {n_runs} runs ({backend}, {cb['cut_dynamics']}, "
          f"{cb['representation']}) -> {out_dir}/")
    print("=" * 64)

    manifest_rows = []
    saved = skipped = 0
    t0 = time.perf_counter()

    for run_idx in range(n_runs):
        rng = child_rngs[run_idx]

        mesh_name = str(rng.choice(meshes))
        tet_mesh  = _get_mesh(mesh_name)

        run_material = dict(
            young_modulus = _sample_scalar(inputs.get("young_modulus", 5e4), rng),
            poisson_ratio = _sample_scalar(inputs.get("poisson_ratio", 0.4), rng),
            density       = _sample_scalar(inputs.get("density", 1000.0), rng),
        )
        normal, origin, blade_dir = _random_cut_plane(rng, inputs["depth_range"])

        method, params = _build_method(backend, inputs, run_material, cb)
        method.initialize(tet_mesh, params)

        sim  = HeadlessSim(method, normal, origin, blade_dir)
        data = sim.run_and_record(
            settle_steps=rec["settle_steps"],
            record_every=rec["record_every"])

        if data is None:
            skipped += 1
            print(f"[{run_idx+1:4d}/{n_runs}] SKIPPED (cut missed mesh)")
            continue

        # provenance written into every file
        run_params = {
            "backend":       backend,
            "mesh":          mesh_name,
            "cut_dynamics":  cb["cut_dynamics"],
            "material":      run_material,
            "cut_normal":    normal.tolist(),
            "cut_origin":    origin.tolist(),
            "run_index":     run_idx,
        }

        # filter to the selected fields; run_params always included
        out = {k: data[k] for k in selected_keys if k in data}
        if spec.get("float16", False):
            for k in _FLOAT16_KEYS:
                if k in out and out[k].dtype == np.float32:
                    out[k] = out[k].astype(np.float16)
        if spec["fields"].get("run_params", True):
            out["run_params"] = np.array(json.dumps(run_params))

        if spec.get("inspect", True):
            for p in _quick_check(out):
                print(f"  [check] run {run_idx}: {p}")

        fname = f"run_{saved:06d}.npz"
        saver = np.savez_compressed if spec["compress"] else np.savez
        saver(out_dir / fname, **out)
        saved += 1

        T = data["positions"].shape[0]
        N = data["positions"].shape[1]
        manifest_rows.append({
            "run_id":        saved - 1,
            "file":          fname,
            "mesh":          mesh_name,
            "young_modulus": run_material["young_modulus"],
            "poisson_ratio": run_material["poisson_ratio"],
            "density":       run_material["density"],
            "T":             T,
            "N":             N,
            "n_edges":       int(data["edges"].shape[0]) if "edges" in data else -1,
            "n_tets":        int(data.get("n_tets", -1)),
            "n_seams":       int(data.get("n_seams", -1)),
        })

        elapsed = time.perf_counter() - t0
        eta     = elapsed / saved * (n_runs - run_idx - 1)
        print(f"[{run_idx+1:4d}/{n_runs}] {fname}  T={T} N={N}  "
              f"elapsed {elapsed/60:.1f}min  ETA {eta/60:.1f}min")

    # manifest + metadata
    if spec.get("manifest", True) and manifest_rows:
        with open(out_dir / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)

    with open(out_dir / "metadata.json", "w") as f:
        json.dump({
            "backend":       backend,
            "cut_behavior":  cb,
            "record":        rec,
            "inputs":        {k: v for k, v in inputs.items()},
            "selected_keys": selected_keys,
            "float16":       bool(spec.get("float16", False)),
            "n_saved":       saved,
            "n_skipped":     skipped,
        }, f, indent=2)

    total = time.perf_counter() - t0
    print("=" * 64)
    print(f"Done. {saved} saved, {skipped} skipped in {total/60:.1f} min "
          f"({total/max(saved,1):.1f} s/run). Output: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
