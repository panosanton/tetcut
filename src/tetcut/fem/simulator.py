"""
Taichi corotational FEM simulator.

GPU-accelerated implicit FEM for tetrahedral meshes.

Elasticity model
----------------
Corotated linear elasticity: linear in strain within the rotated frame,
NOT neo-Hookean. Linearized stiffness for the implicit solve.
    F  = Ds @ B          -- deformation gradient
    R  = polar decomp    -- rotation from F = R @ S
    P  = 2*mu*(F - R)                 -- deviatoric part
       + lam*(tr(R^T F) - 3)*R        -- volumetric part
The volumetric term is NOT optional in the delivered build: volumetric
defaults to True, which is what makes the Poisson ratio realised. _la_eff
is 0 only if the simulator was built with volumetric=False.

Integration
-----------
Implicit Euler via matrix-free preconditioned conjugate gradient (PCG):
    (M - dt^2 * K) v_new = M*v_old + dt*f
Unconditionally stable in the linear sense only, and the delivered solver
is not the linear case: the Jacobian is the rest-shape one rather than the
true tangent, CG runs a fixed iteration budget rather than to convergence,
and the volumetric term can run away at a large dt. Measured on the bunny
at nu = 0.4: dt = 0.01 reached 1005 per cent mean strain with 46 inverted
elements and kept growing, where dt = 0.0025 unwound to rest. See step()
and the adaptive_substeps path.

Preconditioner
--------------
Jacobi (diagonal) preconditioning using the exact diagonal of A = M - dt^2*K.
The K diagonal is component-independent by isotropy and precomputed at init.
Reduces CG iteration count by 2-5x compared to unpreconditioned CG.

Cutting springs
---------------
Compatible with the spring-based cutting interface in render/simulation_system.py.
The _sa/_sb/_sr/_sk arrays hold cutting springs applied as explicit spring forces
on top of the implicit FEM step.  Zeroing _sk[i] breaks a cutting spring without
any topology rebuild.

Capacity-based allocation
-------------------------
Taichi fields are allocated with shape = capacity (>= initial N/M), not the
active mesh size. Kernels take n_v/n_t i32 args and iterate range(n) so unused
slots are never touched. rebuild_topology() re-uploads new mesh data into the
SAME field objects, keeping SNode IDs stable so Taichi's offline cache hits on
subsequent step() calls -- avoiding the ~4s JIT recompile per cut.
"""
import sys
import taichi as ti
import numpy as np

# Force-site trace (debugging the degenerate-tet explosion). Sniffed from argv at
# import time -- like --profile-kernels -- so it is available before argparse and
# without plumbing. When on, step() health-checks forces/velocities/positions
# after every force-manipulation op and reports the FIRST site each frame where a
# field goes bad (NaN/Inf or huge), isolating which op injects the explosion.
_FORCE_TRACE = ('--force-trace' in sys.argv)

# Corotational-tangent trace. Sniffed the same way, for the same reason.
#
# The corotational tangent carries no positive-definiteness guarantee, unlike
# the rest-shape tangent it replaces. That matters more than it looks: _cg
# computes alpha = rz / max(pAp, 1e-30), a guard written when pAp COULD NOT be
# negative, so a negative pAp is not clamped to something small -- it is
# clamped to 1e-30 and alpha becomes ~1e30. One indefinite iteration is enough
# to send the whole mesh to NaN in a single frame.
#
# This reports, per step: whether the cached per-element data went non-finite
# or huge, and whether pAp ever left the positive half-line. Those are the two
# candidate causes and they produce different lines, so one run separates them.
_TANGENT_TRACE = ('--tangent-trace' in sys.argv)

# Lower bound on the eigenvalues of tr(S) I - S under the PSD projection in
# _cache_tangent, which bounds the inverse at 1/_P_FLOOR. Only binds in strong
# tension, where the eigenvalue argument permits an arbitrarily small pairwise
# sum of singular values and would let the dR term run away on a needle. 1.0
# is half the rest value of 2.0, so it never binds on a healthy element.
_P_FLOOR = 1.0


@ti.data_oriented
class _FEMSimulator:
    """
    Implicit corotational FEM on a tetrahedral mesh.

    Interface is intentionally close to _SpringMassSimulator so the ECS system
    can treat both interchangeably via comp.simulator.
    """

    def __init__(self,
                 vertices:        np.ndarray,
                 tetrahedra:      np.ndarray,
                 fixed_mask:      np.ndarray,
                 young_modulus:   float,
                 poisson_ratio:   float,
                 density:         float,
                 gravity:         np.ndarray,
                 damping:         float = 0.0,
                 volumetric:      bool  = True,
                 corotational_tangent: bool = False,
                 tangent_psd:     bool  = True,
                 adaptive_substeps: int = 0,
                 osc_threshold:   int   = 8,
                 osc_hold_frames: int   = 30,
                 capacity_verts:  int   = None,
                 capacity_tets:   int   = None,
                 capacity_factor: int   = 4):
        N = len(vertices)
        M = len(tetrahedra)

        if capacity_verts is None:
            capacity_verts = max(N * capacity_factor, N + 1)
        if capacity_tets is None:
            capacity_tets = max(M * capacity_factor * 2, M + 1)

        self._capacity_verts = int(capacity_verts)
        self._capacity_tets  = int(capacity_tets)
        self._n_verts        = int(N)
        self._n_tets         = int(M)

        self._nu      = float(poisson_ratio)
        self._mu      = float(young_modulus / (2.0 * (1.0 + poisson_ratio)))
        self._la      = float(young_modulus * poisson_ratio /
                              ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))
        self._density = float(density)

        # Volumetric (lambda) term, ON by default.
        #
        # Historically `_la` was computed here and never used: the stress was
        # P = 2 mu (F - R) with no volumetric term, which is the lambda = 0 case
        # of isotropic linear elasticity. The consequence, measured in
        # tests/test_material_model.py, is that `poisson_ratio` did NOT control
        # compressibility -- it only rescaled stiffness through mu -- so the
        # realised constants were nu_eff = 0 and E_eff = E / (1 + nu) for every
        # value of the argument.
        #
        # `volumetric=True` adds the term and realises the requested (E, nu),
        # measured exactly: nu_eff comes back 0.3000, 0.4500 and 0.4900 for
        # those requests, from zero lateral traction under a homogeneous
        # strain (tools/probe_poisson_visible.py).
        #
        # ON BY DEFAULT since the oscillation was closed. It was off while the
        # period-two instability made a ratio of 0.4 or above unusable, which
        # was an integrator stability limit and not a property of the term;
        # the PSD-projected tangent above removes it.
        #
        # What it does NOT fix is locking. Linear tetrahedra cannot represent
        # near-incompressible motion, so a confined deformation comes out
        # artificially stiff: the same bar that measures nu_eff = 0.49 as a
        # material behaves like 0.59 when both ends are pinned. That is the
        # element, and it needs a mixed or stabilised formulation.
        # `_effective_constants()` reports what the material is; only a
        # measurement reports what the mesh does with it.
        self._volumetric = bool(volumetric)
        self._la_eff     = self._la if self._volumetric else 0.0
        # Rotation derivative (dR/dF) in the Jacobian. Off by default; see the
        # trade recorded below the formulas.
        #
        # The default tangent is dP = 2 mu dF (+ lambda tr(dF) I), which holds
        # the rotation at the identity and is built from rest shape only, so
        # it never updates. Measured against a central-difference tangent of
        # the actual force it is 66 to 103 per cent wrong once an element has
        # rotated. That costs nothing while the shear term dominates, but the
        # volumetric term scales as lambda/mu = 2 nu / (1 - 2 nu), which is 49
        # at nu = 0.49, so past some Poisson ratio the badly linearised term
        # is the dominant one, the implicit step stops describing the forces
        # it integrates, and it overshoots hard enough to invert elements.
        #
        # With this on the tangent includes dR/dF and is exact (verified to
        # 1e-8 against finite differences in tools/derive_corotational_tangent.py):
        #
        #     (tr(S) I - S) w = axial(R^T dF - dF^T R),   dR = R [w]x
        #     dP = 2 mu (dF - dR) + lambda [ tr(R^T dF) R + (tr(S) - 3) dR ]
        #
        # The system matrix depends only on the element, not on the
        # perturbation direction, so its inverse is formed ONCE per element
        # per step and reused across all twelve directions. That is what makes
        # it affordable: +4.0 per cent per step on 48,384 tets, 24.481 ms to
        # 25.472 ms (tools/bench_tangent_ballast.py).
        #
        # OFF BY DEFAULT, which is a deliberate trade, not an oversight.
        #
        # What it buys: the reversing fraction under a hard sustained pull
        # drops from 90.1 per cent to 3.0 at nu = 0.45 and from 9.6 to 0.8 at
        # nu = 0.4, with the worst det(F) from -20.9 to -3.0
        # (tools/probe_poisson_threshold.py). That matters only where the
        # volumetric term dominates: lambda/mu = 2 nu / (1 - 2 nu) is 49 at
        # nu = 0.49 but 1.5 at the default nu = 0.3, so at the default this
        # buys little.
        #
        # What it costs, and why it is off: the exact tangent is CORRECT about
        # rigid rotation, which has zero energy in a corotational model, so it
        # offers no resistance to a rotational zero mode. The default tangent
        # is rest-shape linear elasticity, which wrongly penalises rotation
        # and therefore attenuates any rotational motion by m / (m + dt^2 |K|)
        # every step. Sliver culling leaves small groups of elements attached
        # to the mesh by one vertex or one edge, and those have exact
        # rotational zero modes (see _reconnect_islands in
        # methods/simulation_method.py, and tools/probe_islands.py, which
        # found 17 of them on the bunny). With the exact tangent they swing
        # visibly; with this one they are damped into invisibility. The
        # artifact is real either way -- this tangent hides it rather than
        # fixing it -- but the hiding is what the cut currently depends on.
        #
        # So: above nu ~ 0.35 with volumetric=True, turn it back on, and
        # expect the collar artifact to return. _warn_tangent_vs_poisson()
        # says so at startup rather than leaving it silent.
        #
        # CAUTION: the default tangent is deliberately positive semi-definite,
        # which is what guarantees A = M - dt^2 K is SPD and CG is valid. The
        # true corotational tangent carries no such guarantee.
        self._corotational_tangent = bool(corotational_tangent)
        # ... which is what `tangent_psd` restores: a per-element projection
        # onto the positive semi-definite cone, derived and checked against
        # finite differences in tools/derive_psd_projection.py. Not optional
        # in practice -- without it the same pull inverts a quarter of the
        # mesh to det(F) = -5.6e6, because CG truncates on its first iteration
        # and returns its initial guess. The switch exists so the two can be
        # measured against each other, which is what
        # tests/test_tangent_psd_projection.py does.
        self._tangent_psd = bool(tangent_psd)
        self._warn_tangent_vs_poisson()

        self._gravity = gravity.astype(np.float32)
        self._damping = float(damping)

        cv = self._capacity_verts
        ct = self._capacity_tets

        # Per-vertex state
        self.positions  = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self.velocities = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._forces    = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._masses    = ti.field(dtype=ti.f32, shape=cv)
        self._fixed     = ti.field(dtype=ti.i32,  shape=cv)

        # PCG work fields
        self._mul_ans = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._b       = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._r       = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._p       = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        self._z       = ti.Vector.field(3, dtype=ti.f32, shape=cv)
        # [rz, p*Ap, rz_new] -- kept on GPU so the PCG loop has zero Python syncs
        # [rz, pAp, rz_new, halt]. `halt` is the truncated-CG flag: once a
        # direction of non-positive curvature is found, every later iteration
        # is a no-op and the solve returns the best iterate it had.
        self._cg_scalars = ti.field(dtype=ti.f32, shape=4)

        # Jacobi preconditioner
        # _diag_K[i]: per-vertex diagonal of K (component-independent, precomputed at init)
        # _diag[i]:   diagonal of A = M - dt^2*K, rebuilt each step call
        self._diag_K = ti.field(dtype=ti.f32, shape=cv)
        self._diag   = ti.field(dtype=ti.f32, shape=cv)

        if self._corotational_tangent:
            # Refreshed once per step, read by every CG iteration. 19 floats
            # per element: the rotation, the inverse of (tr(S) I - S), and
            # tr(S) for the volumetric term. F is NOT cached, because
            # tr(dR^T F) is identically zero for skew dR^T R against
            # symmetric S, so the term that would need it vanishes.
            self._R_cache    = ti.Matrix.field(3, 3, dtype=ti.f32, shape=ct)
            self._Minv_cache = ti.Matrix.field(3, 3, dtype=ti.f32, shape=ct)
            self._trS_cache  = ti.field(dtype=ti.f32, shape=ct)

        # Adaptive substepping. The one hard fact about the volumetric
        # oscillation is that reducing the time step tenfold prevents the
        # inversions entirely under the same load, which makes it an
        # integration artifact rather than where the material wants to go.
        # This applies that finding only where it is needed: take the step,
        # check whether any element came out near inversion, and if so throw
        # the step away and redo the frame in substeps. A frame that was
        # already fine pays one reduction and nothing else, so the cost falls
        # on exactly the frames that would otherwise be wrong.
        self._adaptive_substeps = int(adaptive_substeps)
        self._osc_threshold     = int(osc_threshold)
        self._osc_hold_frames   = int(osc_hold_frames)
        self._osc_hold          = 0
        self._first_step        = True
        self.osc_peak           = 0
        self.substep_frames     = 0    # frames that needed subdivision
        self.substep_failures   = 0    # frames still bad at the finest step
        self.substep_total      = 0    # extra implicit solves spent
        if self._adaptive_substeps:
            self._pos_save = ti.Vector.field(3, dtype=ti.f32, shape=cv)
            self._vel_save = ti.Vector.field(3, dtype=ti.f32, shape=cv)
            self._vel_prev = ti.Vector.field(3, dtype=ti.f32, shape=cv)
            self._rev_prev = ti.field(dtype=ti.i32, shape=cv)
            self._osc_diag = ti.field(dtype=ti.f32, shape=2)

        if _TANGENT_TRACE:
            # [0] non-finite cache entries, [1] max |Minv| entry,
            # [2] elements that hit the singular guard, [3] pAp <= 0 count,
            # [4] smallest pAp seen this step.
            self._tan_diag  = ti.field(dtype=ti.f32, shape=5)
            self._tan_frame = 0

        # Per-tet rest-shape data
        self._tets   = ti.Vector.field(4, dtype=ti.i32,  shape=ct)
        self._B      = ti.Matrix.field(3, 3, dtype=ti.f32, shape=ct)  # Dm^-1
        self._W      = ti.field(dtype=ti.f32, shape=ct)                # vol/6 (0 = inactive)
        self._W_rest = ti.field(dtype=ti.f32, shape=ct)                # pristine W stash

        # Cutting springs -- same interface as _SpringMassSimulator
        self._sa = np.zeros(0, dtype=np.int32)
        self._sb = np.zeros(0, dtype=np.int32)
        self._sr = np.zeros(0, dtype=np.float32)
        self._sk = np.zeros(0, dtype=np.float32)
        self._stiffness = float(young_modulus)  # placeholder for ECS compat

        # Initial upload (padded to capacity)
        self.velocities.fill(0)
        self._forces.fill(0)
        self._masses.fill(0)
        self._upload_padded_vec3(self.positions, vertices)
        self._upload_padded_int(self._fixed,     fixed_mask)
        self._upload_padded_tet(self._tets,      tetrahedra)

        self._init_tet_data(self._n_tets)
        self._compute_diag_K(self._n_verts, self._n_tets)

    # ------------------------------------------------------------------
    # Capacity helpers
    # ------------------------------------------------------------------

    @property
    def n_verts(self) -> int:
        """Active vertex count (<= capacity)."""
        return self._n_verts

    @property
    def n_tets(self) -> int:
        """Active tet count (<= capacity)."""
        return self._n_tets

    @property
    def vertex_count(self) -> int:
        return self._n_verts

    def effective_constants(self) -> dict:
        """
        The material constants this simulator actually realises, as opposed to
        the ones passed in.

        With `volumetric=True`, which IS the default (see the signature above),
        the requested constants are realised exactly. With `volumetric=False` the
        stress carries no lambda term, so the material is the lambda = 0 case: no
        Poisson effect at all, and a Young's modulus of 2*mu = E/(1+nu). That is
        the case the test harness builds by default, which is not the same thing
        as this class's default and has been confused with it more than once.

        Use these, not the constructor arguments, in any comparison against an
        analytical elasticity solution or in any text that states what material
        was simulated.
        """
        mu, la = self._mu, self._la_eff
        # `volumetric` reports the FLAG, not whether lambda happens to be
        # nonzero: a run with volumetric=True and poisson_ratio=0 legitimately
        # has lambda = 0, and conflating the two made it look as though the term
        # were disabled.
        if la == 0.0:
            return dict(mu=mu, lam=0.0, young_modulus=2.0 * mu,
                        poisson_ratio=0.0, volumetric=self._volumetric)
        return dict(mu=mu, lam=la,
                    young_modulus=mu * (3.0 * la + 2.0 * mu) / (la + mu),
                    poisson_ratio=la / (2.0 * (la + mu)),
                    volumetric=self._volumetric)

    def _upload_padded_vec3(self, field, data: np.ndarray) -> None:
        pad = np.zeros((self._capacity_verts, 3), dtype=np.float32)
        pad[:len(data)] = data.astype(np.float32)
        field.from_numpy(pad)

    def _upload_padded_int(self, field, data: np.ndarray) -> None:
        pad = np.zeros(self._capacity_verts, dtype=np.int32)
        pad[:len(data)] = data.astype(np.int32)
        field.from_numpy(pad)

    def _upload_padded_tet(self, field, data: np.ndarray) -> None:
        pad = np.zeros((self._capacity_tets, 4), dtype=np.int32)
        pad[:len(data)] = data.astype(np.int32)
        field.from_numpy(pad)

    def rebuild_topology(self,
                         vertices:      np.ndarray,
                         tetrahedra:    np.ndarray,
                         fixed_mask:    np.ndarray,
                         velocities:    np.ndarray,
                         rest_positions: np.ndarray = None) -> None:
        """
        Re-upload new mesh state into the existing GPU fields. Avoids JIT
        recompile per cut by keeping SNode IDs stable across calls.

        rest_positions: optional. If provided, temporarily uploaded to the
        positions field before _init_tet_data computes rest-shape inverses B,
        then overwritten with the real `vertices` before returning. This lets
        progressive-cut callers keep the FEM reference config pristine while
        still stepping the sim on the current deformed geometry -- without
        this, every rebuild would set rest shape = current deformed positions
        and the FEM would lose all elastic memory of the pristine mesh.

        Raises if the new mesh exceeds the simulator's allocated capacity.
        """
        N = len(vertices)
        M = len(tetrahedra)
        if N > self._capacity_verts:
            raise RuntimeError(
                f"rebuild_topology: vertex count {N} exceeds capacity {self._capacity_verts}")
        if M > self._capacity_tets:
            raise RuntimeError(
                f"rebuild_topology: tet count {M} exceeds capacity {self._capacity_tets}")

        # Rest-position first (if supplied) so _init_tet_data reads pristine
        # geometry off self.positions. Overwrite with current vertices after.
        if rest_positions is not None:
            self._upload_padded_vec3(self.positions, rest_positions)
        else:
            self._upload_padded_vec3(self.positions, vertices)
        self._upload_padded_vec3(self.velocities, velocities)
        self._upload_padded_int (self._fixed,     fixed_mask)
        self._upload_padded_tet (self._tets,      tetrahedra)

        # _masses is accumulated by _init_tet_data, so it must start at zero.
        self._masses.fill(0)
        self._forces.fill(0)

        # Cutting springs are rebuilt by the caller (extend_springs).
        self._sa = np.zeros(0, dtype=np.int32)
        self._sb = np.zeros(0, dtype=np.int32)
        self._sr = np.zeros(0, dtype=np.float32)
        self._sk = np.zeros(0, dtype=np.float32)

        self._n_verts = int(N)
        self._n_tets  = int(M)

        self._init_tet_data(self._n_tets)
        # Now swap in the true current positions for the step to integrate.
        if rest_positions is not None:
            self._upload_padded_vec3(self.positions, vertices)

        self._compute_diag_K(self._n_verts, self._n_tets)

    # ------------------------------------------------------------------
    # Stable-layout (superset) topology API for progressive cutting.
    #
    # The idea: upload the FULL superset of possible tets (currently-active +
    # currently-inactive) once, compute rest-shape B and W for all of them,
    # then use W=0 to disable a tet without moving it in the field. This
    # avoids re-uploading the whole mesh every frame; per-frame work drops
    # to O(newly-flipped tets) via _flip_tets_delta below.
    # ------------------------------------------------------------------

    def init_superset_topology(self,
                                vertices:       np.ndarray,
                                super_tets:     np.ndarray,
                                tet_active_mask: np.ndarray,
                                fixed_mask:     np.ndarray,
                                velocities:     np.ndarray,
                                rest_positions: np.ndarray = None) -> None:
        """
        Upload the full superset topology into the Taichi fields once.
        `tet_active_mask[c]`=True keeps the tet's W at its real pristine
        value; False sets W=0 so that tet contributes nothing to force /
        mass / stiffness while remaining resident in the field.

        Callers (progressive-cut FEMMethod) run this on the first
        _maybe_grow_split call after B is pressed. Subsequent rebuilds
        use flip_tets_delta() to swap tet activation on a per-frame basis.
        """
        N = len(vertices)
        M = len(super_tets)
        if N > self._capacity_verts:
            raise RuntimeError(
                f"init_superset_topology: vertex count {N} exceeds capacity {self._capacity_verts}")
        if M > self._capacity_tets:
            raise RuntimeError(
                f"init_superset_topology: tet count {M} exceeds capacity {self._capacity_tets}")

        # Upload state.
        if rest_positions is not None:
            self._upload_padded_vec3(self.positions, rest_positions)
        else:
            self._upload_padded_vec3(self.positions, vertices)
        self._upload_padded_vec3(self.velocities, velocities)
        self._upload_padded_int (self._fixed,     fixed_mask)
        self._upload_padded_tet (self._tets,      super_tets)

        # Cutting springs cleared -- progressive-cut FEMMethod doesn't use them.
        self._sa = np.zeros(0, dtype=np.int32)
        self._sb = np.zeros(0, dtype=np.int32)
        self._sr = np.zeros(0, dtype=np.float32)
        self._sk = np.zeros(0, dtype=np.float32)

        self._n_verts = int(N)
        self._n_tets  = int(M)

        # Compute B and W (pristine) for all superset tets, and accumulate
        # masses from ALL of them; then subtract contributions from inactive
        # tets and zero their W.
        self._masses.fill(0)
        self._forces.fill(0)
        self._init_tet_data(self._n_tets)

        # Now current positions become the sim state (B was computed from rest).
        if rest_positions is not None:
            self._upload_padded_vec3(self.positions, vertices)

        # Zero W for currently-inactive tets and subtract their mass contribs.
        inactive_slots = np.where(~tet_active_mask)[0].astype(np.int32)
        if len(inactive_slots) > 0:
            self._deactivate_tets_kernel(inactive_slots)

        self._compute_diag_K(self._n_verts, self._n_tets)

    def flip_tets_delta(self,
                         deact_slots: np.ndarray,
                         act_slots:   np.ndarray) -> None:
        """
        Per-frame progressive-cut delta: deactivate `deact_slots` (set W=0,
        subtract mass) and reactivate `act_slots` (set W back to its stored
        rest value, add mass). B stays fixed since rest shape doesn't change.
        `act_slots` must have had real W computed at init and then zeroed by
        this method previously -- we store the pristine W separately so it
        can be restored.
        """
        if len(deact_slots) == 0 and len(act_slots) == 0:
            return
        if len(deact_slots) > 0:
            self._deactivate_tets_kernel(deact_slots.astype(np.int32))
        if len(act_slots) > 0:
            self._activate_tets_kernel(act_slots.astype(np.int32))
        # diag_K depends on W, so refresh. Fast on GPU (~5ms at 250k tets).
        self._compute_diag_K(self._n_verts, self._n_tets)

    @ti.kernel
    def _deactivate_tets_kernel(self,
                                 slots: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        """
        For each slot: read current W (must be > 0), stash into _W_rest[c],
        subtract mass contribution from its 4 verts, set _W[c] = 0. Safe to
        call idempotently -- if _W[c] was already 0, this is a no-op because
        _W_rest[c] already holds the pristine value and the subtraction sees 0.
        """
        for i in range(slots.shape[0]):
            c = slots[i]
            w = self._W[c]
            if w > 0.0:
                self._W_rest[c] = w
                verts = self._tets[c]
                contrib = w * self._density / 4.0
                for k in ti.static(range(4)):
                    self._masses[verts[k]] -= contrib
                self._W[c] = 0.0

    @ti.kernel
    def _activate_tets_kernel(self,
                               slots: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        """
        For each slot: restore _W[c] from _W_rest[c] and add the mass
        contribution back to its 4 verts. Idempotent for slots already
        active (their W_rest matches their current W).
        """
        for i in range(slots.shape[0]):
            c = slots[i]
            if self._W[c] == 0.0:
                w = self._W_rest[c]
                self._W[c] = w
                verts = self._tets[c]
                contrib = w * self._density / 4.0
                for k in ti.static(range(4)):
                    self._masses[verts[k]] += contrib

    def write_vert_state(self,
                          indices:    np.ndarray,
                          positions:  np.ndarray,
                          velocities: np.ndarray,
                          fixed:      np.ndarray = None) -> None:
        """
        Write per-vertex state for a small batch of newly-activated verts.
        `positions` / `velocities` are (K, 3) float32, `fixed` is (K,) int32
        or None. Uses a Taichi kernel so the writes stay on-GPU and avoid a
        full padded upload.
        """
        if len(indices) == 0:
            return
        idx_i32 = indices.astype(np.int32)
        pos_f32 = positions.astype(np.float32)
        vel_f32 = velocities.astype(np.float32)
        if fixed is None:
            fixed_i32 = np.zeros(len(indices), dtype=np.int32)
        else:
            fixed_i32 = fixed.astype(np.int32)
        self._write_vert_state_kernel(idx_i32, pos_f32, vel_f32, fixed_i32)

    @ti.kernel
    def _write_vert_state_kernel(self,
                                  indices:    ti.types.ndarray(dtype=ti.i32, ndim=1),
                                  positions:  ti.types.ndarray(dtype=ti.f32, ndim=2),
                                  velocities: ti.types.ndarray(dtype=ti.f32, ndim=2),
                                  fixed:      ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(indices.shape[0]):
            v = indices[i]
            self.positions[v]  = ti.Vector([positions[i, 0], positions[i, 1], positions[i, 2]])
            self.velocities[v] = ti.Vector([velocities[i, 0], velocities[i, 1], velocities[i, 2]])
            self._fixed[v]     = fixed[i]

    @ti.kernel
    def _apply_orphan_kinematics_kernel(self,
                                         orphans:  ti.types.ndarray(dtype=ti.i32, ndim=1),
                                         masters:  ti.types.ndarray(dtype=ti.i32, ndim=1),
                                         offsets:  ti.types.ndarray(dtype=ti.f32, ndim=2)):
        """
        Kinematic slaving: orphan[i].position = master[i].position + offset[i],
        orphan[i].velocity = master[i].velocity. All on-GPU, no numpy round-trip.
        Called every FEM step for verts whose only sub-tets were slivers.
        """
        for i in range(orphans.shape[0]):
            o = orphans[i]
            m = masters[i]
            off = ti.Vector([offsets[i, 0], offsets[i, 1], offsets[i, 2]])
            self.positions[o]  = self.positions[m] + off
            self.velocities[o] = self.velocities[m]

    def apply_orphan_kinematics(self,
                                 orphans: np.ndarray,
                                 masters: np.ndarray,
                                 offsets: np.ndarray) -> None:
        """
        Wrap the Taichi kernel. Skips work if there are no orphans.
        """
        if len(orphans) == 0:
            return
        self._apply_orphan_kinematics_kernel(
            orphans.astype(np.int32),
            masters.astype(np.int32),
            offsets.astype(np.float32),
        )

    @ti.kernel
    def _zero_W_rest_kernel(self,
                             slots: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        """
        Zero the stashed pristine W for the given slots so
        _activate_tets_kernel treats them as permanently disabled.

        If a slot is still ACTIVE (_W[c] > 0) when disabled, deactivate it first
        (remove its mass contribution, set _W[c] = 0). Otherwise it keeps
        contributing an elastic force through a now rest-degenerate reference
        (a live sliver's force grows as 1/det through B^T B), which produces a
        huge garbage
        force that flings its verts to infinity. Mirrors _deactivate_tets_kernel.
        """
        for i in range(slots.shape[0]):
            c = slots[i]
            w = self._W[c]
            if w > 0.0:
                verts = self._tets[c]
                contrib = w * self._density / 4.0
                for k in ti.static(range(4)):
                    self._masses[verts[k]] -= contrib
                self._W[c] = 0.0
            self._W_rest[c] = 0.0

    @ti.kernel
    def _pin_verts_kernel(self,
                           indices: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        """Set fixed=1 for given verts so FEM never integrates them."""
        for i in range(indices.shape[0]):
            self._fixed[indices[i]] = 1

    @ti.kernel
    def _set_fixed_kernel(self,
                           indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
                           value:   ti.i32):
        """Set fixed=value for given verts. The unpin counterpart of
        _pin_verts_kernel, which cannot be expressed through
        write_vert_state without also overwriting position and velocity."""
        for i in range(indices.shape[0]):
            self._fixed[indices[i]] = value

    @ti.kernel
    def _apply_edge_interp_kernel(self,
                                   verts: ti.types.ndarray(dtype=ti.i32, ndim=1),
                                   vi:    ti.types.ndarray(dtype=ti.i32, ndim=1),
                                   vj:    ti.types.ndarray(dtype=ti.i32, ndim=1),
                                   t:     ti.types.ndarray(dtype=ti.f32, ndim=1)):
        """
        Kinematic slaving to an EDGE rather than to a single master:
            verts[k] = lerp(vi[k], vj[k], t[k])
        for both position and velocity.

        Used by the cut-vertex gate. A vertex inserted at an edge crossing is
        held on the live interpolation of that edge's two pristine endpoints
        until every sub-tet that will own it has been born. Because the
        subdivision is affine, a sub-tet born around a vertex sitting exactly
        here has F identical to its parent's, so it inherits the parent's
        strain and fires no impulse -- which is the entire point.

        Two masters, not one, is the difference from
        _apply_orphan_kinematics_kernel: an orphan is frozen at an offset from
        a single ORIG and so cannot follow a deforming edge, while a gated
        vertex must track both endpoints or the interpolation it is held at
        stops being the one the unborn sub-tets assume.
        """
        for k in range(verts.shape[0]):
            v = verts[k]
            a = vi[k]
            b = vj[k]
            w = t[k]
            self.positions[v]  = self.positions[a] * (1.0 - w) + self.positions[b] * w
            self.velocities[v] = self.velocities[a] * (1.0 - w) + self.velocities[b] * w

    def apply_edge_interp(self,
                           verts: np.ndarray,
                           vi:    np.ndarray,
                           vj:    np.ndarray,
                           t:     np.ndarray) -> None:
        """Wrap the edge-interpolation kernel. Skips the dispatch when empty."""
        if len(verts) == 0:
            return
        self._apply_edge_interp_kernel(
            verts.astype(np.int32),
            vi.astype(np.int32),
            vj.astype(np.int32),
            t.astype(np.float32),
        )

    def set_fixed(self, indices: np.ndarray, value: int) -> None:
        """Set the fixed flag on a batch of verts without touching their state."""
        if len(indices) == 0:
            return
        self._set_fixed_kernel(indices.astype(np.int32), int(value))

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    @ti.kernel
    def _init_tet_data(self, n_t: ti.i32):
        """Compute rest-shape inverses B and volumes W; accumulate vertex masses."""
        for c in range(n_t):
            verts = self._tets[c]
            Dm = ti.Matrix.cols([
                self.positions[verts[i]] - self.positions[verts[3]]
                for i in range(3)
            ])
            _det = Dm.determinant()
            _w   = ti.abs(_det) / 6.0
            self._W[c] = _w
            # A truly singular rest tet (coincident/coplanar verts) makes
            # Dm.inverse() overflow to inf/nan, which then poisons _compute_diag_K
            # and _matmul via scale*BBt = 0*inf = NaN even when the tet is
            # deactivated (W=0). Zero B for singular tets so their contribution is
            # a clean 0 everywhere. Threshold is far below any valid tet
            # (valid W >= ~1e-6); only near-exactly-degenerate tets are affected,
            # and those carry no physical stiffness anyway.
            if _w > 1e-11:
                self._B[c] = Dm.inverse()
            else:
                self._B[c] = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(4)):
                self._masses[verts[i]] += _w * self._density / 4.0

    @ti.kernel
    def _compute_diag_K(self, n_v: ti.i32, n_t: ti.i32):
        """
        Precompute per-vertex diagonal of the stiffness matrix K (without dt^2 factor).

        Derivation: for tet c, vertex u in {0,1,2}, the diagonal of the
        linearised K contribution is W * 2*mu * (B @ B.T)[u,u].
        For vertex 3 (the anchor), it is W * 2*mu * ||B.T @ [1,1,1]||^2.
        The result is component-independent due to isotropy.
        Called once at init; must be called again if topology changes.

        Volumetric term: its exact diagonal entry is W * lambda * B[u,d]^2,
        which unlike the mu term DOES depend on the component d. Averaging over
        the three components gives W * lambda * (B @ B.T)[u,u] / 3, so the
        combined scale is W * (2*mu + lambda/3) and the per-vertex scalar layout
        is preserved. The average is exact for the trace and only approximate
        per component, which is harmless: this array is a Jacobi preconditioner,
        so it affects CG convergence rate, never the solution.
        """
        for i in range(n_v):
            self._diag_K[i] = 0.0
        for c in range(n_t):
            verts = self._tets[c]
            B_c   = self._B[c]
            W_c   = self._W[c]
            scale = W_c * (2.0 * self._mu + self._la_eff / 3.0)
            BBt   = B_c @ B_c.transpose()
            for u in ti.static(range(3)):
                self._diag_K[verts[u]] += scale * BBt[u, u]
            # vertex 3: K_diag = scale * 1^T B B^T 1  (sum over i,j of (B@B^T)[i,j])
            one    = ti.Vector([1.0, 1.0, 1.0])
            Bt_one = B_c.transpose() @ one
            self._diag_K[verts[3]] += scale * Bt_one.dot(Bt_one)

    @ti.kernel
    def _build_diag(self, dt: ti.f32, n_v: ti.i32):
        """Build preconditioner diagonal: 1.0 for fixed DOFs, masses+dt^2*K for free DOFs."""
        for i in range(n_v):
            if self._fixed[i] == 1:
                self._diag[i] = 1.0
            else:
                # max(mass, 0) because progressive deactivation can leave a
                # vertex with a slightly NEGATIVE mass: it subtracts each
                # deactivated tet's share, and a vertex whose every tet is
                # gone lands near zero, where rounding in the subtract/add
                # pair can tip it under. Measured after one cut: min mass
                # -5.722e-06 against a median of 1.49, and 41 vertices at
                # exactly zero.
                d = ti.max(self._masses[i], 0.0) + dt * dt * self._diag_K[i]
                # Such a vertex has no live element either, so diag_K is ~0
                # and d is ~0. The old code handed that to
                # z = r / ti.max(diag, 1e-30), which does not prevent a
                # division by zero so much as manufacture 1e30: z reached
                # 3.5e22, pAp went to -inf, and the truncation below halted
                # the solve on iteration 1 -- every frame, after every cut,
                # in every configuration. An identity row instead leaves the
                # vertex out of the solve, which is correct, because a
                # massless vertex with no element has no dynamics. 1e-12 is
                # far below anything physical here; the smallest legitimate
                # diagonal measured on an intact mesh is 7.7e-03.
                self._diag[i] = d if d > 1e-12 else 1.0

    # ------------------------------------------------------------------
    # Force computation
    # ------------------------------------------------------------------

    @ti.kernel
    def _clear_forces(self, n_v: ti.i32):
        for i in range(n_v):
            self._forces[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _get_force(self, gravity: ti.types.ndarray(dtype=ti.f32, ndim=1),
                   n_v: ti.i32, n_t: ti.i32):
        """Corotational elastic forces + gravity."""
        grav = ti.Vector([gravity[0], gravity[1], gravity[2]])
        for c in range(n_t):
            # Deactivated / degenerate tets carry no elastic force. Skipping them
            # also avoids a singular-rest-tet's stress feeding the force sum.
            if self._W[c] <= 0.0:
                continue
            verts = self._tets[c]
            Ds = ti.Matrix.cols([
                self.positions[verts[i]] - self.positions[verts[3]]
                for i in range(3)
            ])
            F = Ds @ self._B[c]

            # Polar decomposition: F = R @ S, R is a rotation
            #
            # R is a ROTATION even when det(F) < 0, i.e. when the element has
            # folded through itself. That is not generally true of a polar
            # decomposition: the textbook one (and numpy's) returns a
            # REFLECTION there, det(R) = -1, which would make the element
            # measure itself against a mirrored rest shape, report itself as
            # mildly stretched while inside out, and push itself further in.
            # Taichi's is built on its own SVD, which returns proper
            # rotations and absorbs the sign into the smallest singular
            # value -- the convention Irving, Teran and Fedkiw (2004) adopt
            # for exactly this reason. So the force on an inverted element is
            # already correctly restoring here, for free.
            #
            # Verified in tools/probe_polar_inverted.py (det(R) = +1 at
            # det(F) down to -2, against -1 from numpy) and by
            # tools/probe_invertible.py, which found an explicit
            # singular-value stress path agreeing with this one to float32
            # noise on inverted meshes.
            #
            # What is NOT handled is Irving's other half: clamping the
            # singular values near zero so the force stays bounded through a
            # degenerate configuration. Elements that invert are therefore
            # signed correctly but not bounded. A clamp was implemented and
            # removed: it was built on the theory that the oscillation came
            # from a force discontinuity at near-flat elements, and the
            # measurement that appeared to support it used a load (one hard
            # steady pull) later shown not to be what provokes the
            # oscillation at all.
            R, S = ti.polar_decompose(F)
            trS = (R.transpose() @ F).trace()
            # Corotational stress. The second term is the volumetric part,
            # d/dF of (lambda/2) * tr(R^T F - I)^2 with R held fixed; it reduces
            # to lambda * tr(epsilon) * I at small strain, which is what makes
            # the Poisson ratio mean anything. _la_eff is 0 unless the simulator
            # was built with volumetric=True (see __init__).
            P = 2.0 * self._mu * (F - R)
            if ti.static(self._la_eff != 0.0):
                P += self._la_eff * (trS - 3.0) * R
            H = -self._W[c] * P @ self._B[c].transpose()

            for i in ti.static(range(3)):
                f = ti.Vector([H[j, i] for j in range(3)])
                self._forces[verts[i]] += f
                self._forces[verts[3]] -= f

        for i in range(n_v):
            # max(mass, 0): see _build_diag. A negative mass would be
            # accelerated the wrong way by gravity.
            self._forces[i] += grav * ti.max(self._masses[i], 0.0)

    @ti.kernel
    def _apply_spring_forces(self,
                              sa: ti.types.ndarray(dtype=ti.i32, ndim=1),
                              sb: ti.types.ndarray(dtype=ti.i32, ndim=1),
                              sr: ti.types.ndarray(dtype=ti.f32, ndim=1),
                              sk: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        """Explicit spring forces -- used for cutting springs."""
        for s in range(sa.shape[0]):
            a = sa[s]
            b = sb[s]
            d = self.positions[b] - self.positions[a]
            length = d.norm()
            if length > 1e-8:
                f = sk[s] * (length - sr[s]) * (d / length)
                self._forces[a] += f
                self._forces[b] -= f

    # ------------------------------------------------------------------
    # Implicit integration -- preconditioned conjugate gradient (PCG)
    # ------------------------------------------------------------------

    @ti.kernel
    def _get_b(self, dt: ti.f32, n_v: ti.i32):
        """RHS of the linear system: b = M*v + dt*f; zero for fixed DOFs (Dirichlet BC)."""
        for i in range(n_v):
            if self._fixed[i] == 1:
                self._b[i] = ti.Vector([0.0, 0.0, 0.0])
            else:
                # max(mass, 0) to match the operator; see _build_diag.
                self._b[i] = (ti.max(self._masses[i], 0.0) * self.velocities[i]
                              + dt * self._forces[i])

    def _warn_tangent_vs_poisson(self) -> None:
        """
        The dropped-dR tangent is safe at low Poisson ratio and a trap at high
        one, so say which case this run is in rather than leaving it silent.

        The badly linearised term scales as lambda/mu = 2 nu / (1 - 2 nu),
        which is 1.5 at nu = 0.3 and 49 at nu = 0.49. Past roughly nu = 0.35
        it dominates, the implicit step stops describing the forces it
        integrates, and elements invert: measured at 9.6 per cent of elements
        reversing at nu = 0.4 and 90.1 per cent at nu = 0.45, against 0.8 and
        3.0 with the exact tangent (tools/probe_poisson_threshold.py).
        """
        if self._corotational_tangent or not self._volumetric:
            return
        nu = float(self._nu)
        if nu < 0.35:
            return
        print(f"[FEM] WARNING: volumetric term on at nu={nu:.3g} with the "
              f"corotational tangent OFF. The implicit step is linearised "
              f"with the rotation held at rest, which is 66 to 103 per cent "
              f"wrong once an element rotates, and at this Poisson ratio the "
              f"volumetric term dominates: expect inverted elements (9.6 per "
              f"cent reversing at nu=0.4, 90.1 at 0.45). Pass "
              f"corotational_tangent=True, and expect the collar artifact to "
              f"return with it.", flush=True)

    @ti.kernel
    def _cache_tangent(self, n_t: ti.i32):
        """Refresh the per-element data the corotational tangent needs.

        Once per step. Everything here depends on the element's current
        configuration but NOT on the perturbation direction, which is why it
        can be hoisted out of the twelve-direction loop in _matmul and out of
        the CG iteration entirely.
        """
        for c in range(n_t):
            if self._W[c] <= 0.0:
                continue
            verts = self._tets[c]
            Ds = ti.Matrix.cols([
                self.positions[verts[i]] - self.positions[verts[3]]
                for i in range(3)
            ])
            # ti.svd, not ti.polar_decompose, because the projection below
            # needs the eigenvectors of S and not just S itself. This is not
            # an extra cost: Taichi implements polar_decompose by calling its
            # own svd and multiplying the factors back together.
            #
            # Contract, pinned in tools/probe_taichi_svd.py: F = U sig V^T
            # with det(U) = det(V) = +1 always, singular values descending,
            # and the sign of det(F) absorbed into sig[2,2]. So R = U V^T is a
            # proper rotation even on an inverted element, S = V sig V^T, and
            # the columns of V are the eigenvectors of S with eigenvalues sig.
            U, sig, V = ti.svd(Ds @ self._B[c])
            R = U @ V.transpose()
            s = ti.Vector([sig[0, 0], sig[1, 1], sig[2, 2]])
            trS = s[0] + s[1] + s[2]
            # M = tr(S) I - S, whose eigenvalues are the PAIRWISE SUMS
            # p_i = s_j + s_k, with eigenvectors the columns of V. Building
            # its inverse from that spectrum rather than calling .inverse()
            # is what makes the projection a single max().
            #
            # WHY A CLAMP. dP/dF decomposes into three scaling modes, three
            # flip modes at 2mu, and three TWIST modes, one per eigenvector of
            # M, whose eigenvalues are
            #
            #     2mu - (2/p_i) * (2mu - lambda*(tr(S) - 3))
            #
            # and only these can be negative. A negative one makes
            # A = M - dt^2 K indefinite and conjugate gradient invalid, which
            # is what was measured: p^T A p = -2.65e4 at frame 416 of a drag,
            # mesh gone in that frame. Since each twist mode is governed by
            # exactly one eigenvalue of M, raising p_i to the point where its
            # mode reaches zero IS the full analytic eigenvalue projection of
            # Teran et al. (2005), with no 9x9 eigendecomposition anywhere.
            #
            # WHERE THE THRESHOLD IS. Writing K = 2mu - lambda*(tr(S) - 3),
            # the mode is non-negative when p_i >= K/mu. The deviatoric-only
            # result quoted in the literature, p >= 2, is the lambda = 0 case
            # of this and is NOT sufficient here: at nu = 0.4 it leaves a
            # relative eigenvalue of -1.8 behind, at nu = 0.45 -2.3, measured
            # over 2000 random deformation gradients per ratio in
            # tools/derive_psd_projection.py. Those are precisely the ratios
            # that break, so the textbook clamp would have looked like a fix
            # and fixed nothing.
            #
            # THE FLOOR. K/mu goes non-positive in strong tension, where every
            # mode is already positive and no clamp is needed, but p_i can
            # still be near zero there (a needle), which would send Minv to
            # infinity. _P_FLOOR bounds Minv at 1/_P_FLOOR regardless.
            #
            # COST IN ACCURACY: none at all where the exact tangent was
            # already definite (rest, stretch, rotation reproduce it to
            # 0.0 per cent), degrading toward the default dR = 0 tangent only
            # in compression and inversion, where the exact one could not be
            # used at all.
            Mi = ti.Matrix.zero(ti.f32, 3, 3)
            projected = 0
            if ti.static(self._tangent_psd):
                K = 2.0 * self._mu - self._la_eff * (trS - 3.0)
                p_lo = ti.max(K / self._mu, _P_FLOOR)
                for i in ti.static(range(3)):
                    vi = ti.Vector([V[0, i], V[1, i], V[2, i]])
                    p_i = trS - s[i]
                    if p_i < p_lo:
                        projected = 1
                    Mi += (1.0 / ti.max(p_i, p_lo)) * vi.outer_product(vi)
            else:
                # Exact, unprojected -- kept only so the two can be measured
                # against each other. M goes singular when two singular values
                # sum to zero, reachable once an element inverts; Minv = 0
                # there degrades to the default tangent rather than to a wrong
                # answer, but says nothing about definiteness.
                M = trS * ti.Matrix.identity(ti.f32, 3) - V @ sig @ V.transpose()
                d = M.determinant()
                scale = ti.max(1.0, ti.abs(trS)) ** 3
                if ti.abs(d) > 1e-6 * scale:
                    Mi = M.inverse()
            self._R_cache[c]    = R
            self._trS_cache[c]  = trS
            self._Minv_cache[c] = Mi
            if ti.static(_TANGENT_TRACE):
                worst = 0.0
                nbad = 0
                for i in ti.static(range(3)):
                    for j in ti.static(range(3)):
                        worst = ti.max(worst, ti.abs(Mi[i, j]))
                        # x != x is the NaN test; f32 has no isnan in Taichi.
                        if Mi[i, j] != Mi[i, j]:
                            nbad += 1
                        if ti.abs(Mi[i, j]) > 1e30:
                            nbad += 1
                        if R[i, j] != R[i, j]:
                            nbad += 1
                if nbad > 0:
                    self._tan_diag[0] += 1.0
                ti.atomic_max(self._tan_diag[1], worst)
                if projected == 1:
                    self._tan_diag[2] += 1.0

    @ti.kernel
    def _reset_tan_diag(self):
        """MEASUREMENT ONLY (gated by --tangent-trace)."""
        self._tan_diag[0] = 0.0
        self._tan_diag[1] = 0.0
        self._tan_diag[2] = 0.0
        self._tan_diag[3] = 0.0
        self._tan_diag[4] = 1e30

    def _report_tan_diag(self):
        """MEASUREMENT ONLY (gated by --tangent-trace). One sync per step.

        Prints on any frame where something went wrong, and every 60th frame
        otherwise so a clean run is visibly clean rather than merely silent.
        """
        if getattr(self, '_tan_quiet', False):
            return          # a sweep reads _tan_diag itself; see tools/
        d = self._tan_diag.to_numpy()
        self._tan_frame += 1
        bad = (d[0] > 0 or d[3] > 0)
        if not bad and self._tan_frame % 60 != 0:
            return
        print('[TangentTrace] frame %d: cache nan=%d maxMinv=%.3e '
              'psd_projected=%d | pAp neg=%d min=%.4g%s'
              % (self._tan_frame, int(d[0]), d[1], int(d[2]), int(d[3]),
                 d[4],
                 '   <-- INDEFINITE, solve truncated' if d[3] > 0 else ''),
              flush=True)

    @ti.func
    def _tet_jacobian(self, c: ti.i32, dv, dt: ti.f32):
        """-dt^2 times element c's contribution to K @ dv, as a 4x3 block of
        nodal vectors in the element's own node order.

        Lifted out of _matmul on 2026-11-21 so the tangent exists in exactly
        one place: _matmul and the fused _cg_iter both inline this. ti.func is
        inlined, so the call costs nothing and the parallel loop stays with
        the caller. `dv` is the caller's 3x3 of edge velocity differences,
        which is why this body has no side effects and can be shared.
        """
        W_c = self._W[c]
        B_c = self._B[c]
        # Per-element quantities, formed once rather than once per direction.
        Rc = ti.Matrix.identity(ti.f32, 3)
        Minv = ti.Matrix.zero(ti.f32, 3, 3)
        trS_m3 = 0.0
        if ti.static(self._corotational_tangent):
            Rc = self._R_cache[c]
            Minv = self._Minv_cache[c]
            trS_m3 = self._trS_cache[c] - 3.0
        # Local accumulator so the caller issues one atomic per (node, axis)
        # instead of nine per direction, all of which used to target the same
        # address. Measured as no faster on its own, because the GPU is idle
        # waiting on Python-side dispatch, but it is strictly less work and it
        # is what makes this body side-effect free.
        acc = ti.Matrix.zero(ti.f32, 4, 3)
        for u in ti.static(range(4)):
            for d in ti.static(range(3)):
                dD = ti.Matrix.zero(ti.f32, 3, 3)
                if ti.static(u == 3):
                    for j in ti.static(range(3)):
                        dD[d, j] = -1
                else:
                    dD[d, u] = 1
                dF = dD @ B_c
                # Jacobian of the stress with the rotation held fixed at
                # R = I, matching how this matrix has always been built
                # (from rest shape only, so it stays constant across the
                # solve). The volumetric part is then lambda * tr(dF) * I.
                # Both terms are positive semi-definite, so A = M - dt^2 K
                # stays symmetric positive definite and CG remains valid.
                dP = 2.0 * self._mu * dF
                if ti.static(self._la_eff != 0.0):
                    dP += self._la_eff * dF.trace() * ti.Matrix.identity(ti.f32, 3)
                if ti.static(self._corotational_tangent):
                    # dR/dF, the term the default tangent drops.
                    #   (tr(S) I - S) w = axial(R^T dF - dF^T R)
                    #   dR = R [w]x
                    # Scale the axial vector correctly or the whole term
                    # reads as a no-op: 2x too large leaves the tangent
                    # error IDENTICAL to applying no correction, and 2x
                    # too small leaves it exactly halved. Neither looks
                    # like a wrong answer. Verified numerically in
                    # tools/verify_corotational_tangent.py, not by eye.
                    R_dF = Rc.transpose() @ dF
                    # Ax is ALREADY antisymmetric, so its axial vector
                    # is read straight off: no factor of 2 to undo here.
                    # (The numpy derivation halves, because it forms
                    # A[2,1] - A[1,2], which doubles. Carrying that 0.5
                    # across halved the correction and halved the error
                    # instead of removing it.)
                    Ax = R_dF - R_dF.transpose()
                    axl = ti.Vector([Ax[2, 1], Ax[0, 2], Ax[1, 0]])
                    om = Minv @ axl
                    dR = Rc @ ti.Matrix([[0.0, -om[2], om[1]],
                                         [om[2], 0.0, -om[0]],
                                         [-om[1], om[0], 0.0]])
                    dP = 2.0 * self._mu * (dF - dR)
                    if ti.static(self._la_eff != 0.0):
                        # tr(dR^T F) is identically zero (skew against
                        # symmetric), so only these two terms survive.
                        dP += self._la_eff * (
                            R_dF.trace() * Rc
                            + trS_m3 * dR)
                dH = -W_c * dP @ B_c.transpose()
                # Summed in the same order the global accumulation ran
                # it, with dt^2 factored out of the nine terms. Not
                # bitwise identical to the old form, but the atomic
                # order across elements was already nondeterministic, so
                # last-bit agreement was never a property of this kernel.
                s = 0.0
                for i in ti.static(range(3)):
                    for j in ti.static(range(3)):
                        s += dH[j, i] * dv[i, j]
                acc[u, d] = -(dt ** 2) * s
        return acc

    @ti.kernel
    def _matmul(self, ret: ti.template(), vel: ti.template(),
                dt: ti.f32, n_v: ti.i32, n_t: ti.i32):
        """
        Matrix-free product A*vel where A = M - dt^2*K.
        Fixed DOFs use identity rows so CG enforces v=0 there without a post-process.

        Kept, with its ti.template() arguments, because the tests and tools
        assemble A one column at a time through it, and because _cg still
        needs one A*v0 before the loop. The iterations themselves go through
        _cg_iter, which inlines the same product from the same ti.func.
        """
        for i in range(n_v):
            if self._fixed[i] == 1:
                ret[i] = vel[i]
            else:
                # max(mass, 0) keeps A = M - dt^2 K positive semi-definite,
                # which is the property CG needs; see _build_diag.
                ret[i] = ti.max(self._masses[i], 0.0) * vel[i]
        for c in range(n_t):
            verts = self._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = vel[verts[i]][j] - vel[verts[3]][j]
            acc = self._tet_jacobian(c, dv, dt)
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    ret[verts[u]][d] += acc[u, d]
        # Overwrite fixed DOF rows: tet loop may have added stiffness contributions to them
        for i in range(n_v):
            if self._fixed[i] == 1:
                ret[i] = vel[i]

    @ti.kernel
    def _pcg_init(self, n_v: ti.i32):
        """r = b - A*v0; z = diag^-1 * r; p = z; scalars[0] = r*z"""
        rz = 0.0
        for i in range(n_v):
            r_i = self._b[i] - self._mul_ans[i]
            z_i = r_i / ti.max(self._diag[i], 1e-30)
            self._r[i] = r_i
            self._z[i] = z_i
            self._p[i] = z_i
            rz += r_i.dot(z_i)
        self._cg_scalars[0] = rz
        self._cg_scalars[3] = 0.0

    @ti.kernel
    def _cg_iter(self, dt: ti.f32, n_v: ti.i32, n_t: ti.i32):
        """One PCG iteration in ONE kernel call: A*p, p.Ap, the velocity and
        residual update, and the new search direction.

        This was four kernels until 2026-11-21, which cost four Python-side
        dispatches per iteration. Measured on an RTX 4060 Laptop: a ti.kernel
        call costs about 0.16 ms from Python whatever it does, a step makes
        110 of them, and the GPU finishes each launch long before the next
        arrives -- enqueue 200 calls without syncing and the drain is 0.000
        ms. So the solver was bound by dispatch, not by GPU work, which is
        also why its cost was flat from 9k to 170k tets.

        Taichi runs successive top-level loops of one kernel in order, and
        still emits each as its own CUDA launch, so this is the same
        arithmetic in the same sequence for a quarter of the dispatch. A
        standalone A/B of exactly this transformation measured 2.5x on the
        solve and verified the two forms agree to 1e-6, which is f32
        reduction order; see tools/bench_kernel_fusion.py.

        The loops are, in order: A*p (three), p.Ap, the update, the new p.
        """
        # ---- A*p: the matrix-free product, ret = _mul_ans, vel = _p ------
        for i in range(n_v):
            if self._fixed[i] == 1:
                self._mul_ans[i] = self._p[i]
            else:
                # max(mass, 0); see _build_diag.
                self._mul_ans[i] = ti.max(self._masses[i], 0.0) * self._p[i]
        for c in range(n_t):
            verts = self._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = self._p[verts[i]][j] - self._p[verts[3]][j]
            acc = self._tet_jacobian(c, dv, dt)
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    self._mul_ans[verts[u]][d] += acc[u, d]
        # Overwrite fixed DOF rows: tet loop may have added stiffness contributions to them
        for i in range(n_v):
            if self._fixed[i] == 1:
                self._mul_ans[i] = self._p[i]

        # ---- pAp = p . (A p), kept on the GPU ---------------------------
        pAp = 0.0
        for i in range(n_v):
            pAp += self._p[i].dot(self._mul_ans[i])
        self._cg_scalars[1] = pAp
        if ti.static(_TANGENT_TRACE):
            # p^T A p <= 0 means A is no longer positive definite, which the
            # alpha guard below does NOT handle: it clamps to 1e-30 and the
            # step length explodes rather than shrinking.
            if pAp <= 0.0:
                self._tan_diag[3] += 1.0
            self._tan_diag[4] = ti.min(self._tan_diag[4], pAp)

        # ---- alpha; v += alpha*p; r -= alpha*Ap; z = precond(r) ----------
        # Truncated CG. The old line was
        #
        #     alpha = rz / ti.max(pAp, 1e-30)
        #
        # which guards against pAp being a SMALL POSITIVE number and is
        # actively dangerous when pAp is negative: max(-2.65e4, 1e-30) is
        # 1e-30, so alpha becomes about 1e30 and one iteration sends every
        # free vertex to NaN. That was unreachable while the tangent was
        # positive semi-definite by construction, and reachable the moment it
        # was not: measured at frame 416 of a drag, pAp = -2.65e4, mesh gone
        # in that frame.
        #
        # Non-positive curvature means the quadratic model has no minimum
        # along p, so there is no step length to compute. The standard answer
        # (the Steihaug truncation) is to stop and keep the best iterate so
        # far, which is what `halt` does: alpha is zero from here on, the
        # remaining iterations are no-ops, and the solve returns an
        # under-converged but finite velocity instead of an infinite one.
        # Worst case the frame is solved less accurately; the implicit step
        # stays bounded. Unchanged by the fusion: `halt` lives in a GPU
        # scalar, so a truncated solve still runs its remaining iterations as
        # no-ops exactly as before, with no host-side branch.
        halt = self._cg_scalars[3]      # read before the write, not after
        if pAp <= 0.0:
            halt = 1.0
            self._cg_scalars[3] = 1.0
        alpha = 0.0
        if halt == 0.0:
            alpha = self._cg_scalars[0] / ti.max(pAp, 1e-30)
        rz_new = 0.0
        for i in range(n_v):
            self.velocities[i] += alpha * self._p[i]
            r_i = self._r[i] - alpha * self._mul_ans[i]
            z_i = r_i / ti.max(self._diag[i], 1e-30)
            self._r[i] = r_i
            self._z[i] = z_i
            rz_new += r_i.dot(z_i)
        self._cg_scalars[2] = rz_new

        # ---- beta, then the new search direction ------------------------
        beta = self._cg_scalars[2] / ti.max(self._cg_scalars[0], 1e-30)
        for i in range(n_v):
            self._p[i] = self._z[i] + beta * self._p[i]
        self._cg_scalars[0] = self._cg_scalars[2]

    def _cg(self, dt: float, cg_iters: int = 20):
        """Zero-sync PCG: rz, pAp scalars live in _cg_scalars on GPU throughout."""
        nv = self._n_verts
        nt = self._n_tets
        self._get_b(dt, nv)
        self._build_diag(dt, nv)
        self._matmul(self._mul_ans, self.velocities, dt, nv, nt)
        self._pcg_init(nv)
        for _ in range(cg_iters):
            # One Python-side dispatch per iteration instead of four. What
            # this solver spends its time on is dispatch, not GPU work; see
            # _cg_iter.
            self._cg_iter(dt, nv, nt)

    # ------------------------------------------------------------------
    # Boundary conditions and position update
    # ------------------------------------------------------------------

    @ti.kernel
    def _apply_fixed(self, n_v: ti.i32):
        """Zero velocities of pinned vertices."""
        for i in range(n_v):
            if self._fixed[i] == 1:
                self.velocities[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _integrate(self, dt: ti.f32, damping: ti.f32, v_max: ti.f32, n_v: ti.i32):
        for i in range(n_v):
            if self._fixed[i] == 0:
                v = self.velocities[i] * (1.0 - damping * dt)
                speed = v.norm()
                if speed > v_max:
                    v *= v_max / speed
                self.velocities[i] = v
                self.positions[i] += dt * v

    # ------------------------------------------------------------------
    # Public step
    # ------------------------------------------------------------------

    def _fcheck(self, tag: str):
        """MEASUREMENT ONLY (gated by --force-trace). After a force-manip op,
        check forces/velocities/positions for the FIRST bad value this frame and
        report which op (tag) introduced it. `step-start` firing means the badness
        arrived from OUTSIDE simulator.step (the method-level opening/orphan ops)."""
        if not _FORCE_TRACE:
            return
        # Report only the FIRST bad site across the whole run, then stop -- once
        # the explosion appears it persists every frame, so this keeps the output
        # to the single culprit line (op + frame + worst vert).
        if self._dbg_reported or getattr(self, '_dbg_explosion_found', False):
            return
        nv = self._n_verts
        F = self._forces.to_numpy()[:nv]
        V = self.velocities.to_numpy()[:nv]
        P = self.positions.to_numpy()[:nv]
        fnan = int((~np.isfinite(F)).sum())
        vnan = int((~np.isfinite(V)).sum())
        pnan = int((~np.isfinite(P)).sum())
        fmx = float(np.abs(np.nan_to_num(F)).max()) if F.size else 0.0
        vmx = float(np.abs(np.nan_to_num(V)).max()) if V.size else 0.0
        pmx = float(np.abs(np.nan_to_num(P)).max()) if P.size else 0.0
        bad = (fnan or vnan or pnan or fmx > 1e3 or vmx > 1e2 or pmx > 5e1)
        if bad:
            self._dbg_reported = True
            self._dbg_explosion_found = True
            if fnan or fmx > 1e3:
                _fld, _arr = 'F', F
            elif vnan or vmx > 1e2:
                _fld, _arr = 'V', V
            else:
                _fld, _arr = 'P', P
            _mag = np.linalg.norm(np.nan_to_num(_arr, nan=1e30, posinf=1e30,
                                                neginf=1e30), axis=1)
            _wi = int(np.argmax(_mag))
            print(f"[ForceTrace] frame {self._dbg_frame}: FIRST-BAD after "
                  f"'{tag}' | F(max={fmx:.3e} nan={fnan}) V(max={vmx:.3e} "
                  f"nan={vnan}) P(max={pmx:.3e} nan={pnan}) | worst {_fld} "
                  f"vert {_wi}", flush=True)

    @ti.kernel
    def _save_state(self, n_v: ti.i32):
        for i in range(n_v):
            self._pos_save[i] = self.positions[i]
            self._vel_save[i] = self.velocities[i]

    @ti.kernel
    def _restore_state(self, n_v: ti.i32):
        for i in range(n_v):
            self.positions[i]  = self._pos_save[i]
            self.velocities[i] = self._vel_save[i]

    @ti.kernel
    def _store_vel_prev(self, n_v: ti.i32):
        for i in range(n_v):
            self._vel_prev[i] = self.velocities[i]

    @ti.kernel
    def _measure_alternation(self, n_v: ti.i32):
        """Fraction of moving vertices whose velocity reversed this frame.

        The instability being detected is period-2: velocity flips sign every
        frame while the body barely moves. A vertex counts as reversed when
        its velocity turns more than 90 degrees from the previous frame, and
        counts at all only when both frames carry real speed, so a mesh at
        rest reports zero rather than noise.

        This replaced a det(F) trigger. Inversion looked like the obvious
        signal and is not: a hard pull inverts elements at EVERY Poisson
        ratio, including nu = 0 where nothing is wrong, so that trigger fired
        on 99 per cent of frames and cost thirty extra solves each. Measured
        contrast on this detector: a quiet grab runs at 0 to 2 per cent, an
        unstable one at 60 to 100.
        """
        rev = 0
        persist = 0
        for i in range(n_v):
            if self._fixed[i] == 0:
                v = self.velocities[i]
                vp = self._vel_prev[i]
                r = 0
                if v.norm() > 1e-3 and vp.norm() > 1e-3 and v.dot(vp) < 0.0:
                    r = 1
                    rev += 1
                    # Reversed on this frame AND the previous one. Ordinary
                    # motion, a body ringing after a shove, reverses at its
                    # own period, which is many frames long. Only a period-2
                    # numerical mode reverses on consecutive frames, so this
                    # separates the instability from physics far more sharply
                    # than reversal alone.
                    if self._rev_prev[i] == 1:
                        persist += 1
                self._rev_prev[i] = r
        self._osc_diag[0] = ti.cast(rev, ti.f32)
        self._osc_diag[1] = ti.cast(persist, ti.f32)

    def _alternation(self) -> int:
        """Vertices flip-flopping on consecutive frames. One sync per frame.

        A COUNT, not a fraction. The first version used the global fraction
        over every free vertex and never fired once: the oscillation is
        local, perhaps a hundred vertices, while a drag has most of a
        41,691-vertex mesh in gentle motion, so a region reading 72 per cent
        on its own vertices diluted to about 0.2 per cent globally. A count
        does not care how big the quiet part of the mesh is.
        """
        self._measure_alternation(self._n_verts)
        return int(self._osc_diag.to_numpy()[1])

    def step(self, dt: float, damping: float, v_max: float = 10.0,
             cg_iters: int = 20):
        if not self._adaptive_substeps:
            self._step_once(dt, damping, v_max, cg_iters)
            return

        # Measured on the bunny at nu = 0.4 by halving dt on an established
        # oscillation: at dt = 0.01 the region ran away to 1005 per cent mean
        # strain with 46 inverted elements and kept growing; at 0.0025 it
        # unwound to rest, 0.4 per cent strain and zero inverted, within about
        # twenty frames. The integrator was running two to four times past its
        # own stability limit, and the material recovers once inside it. So a
        # bad frame is redone at a quarter step, and only a bad frame is.
        self._save_state(self._n_verts)
        self._step_once(dt, damping, v_max, cg_iters)

        if self._first_step:
            self._first_step = False
            self._store_vel_prev(self._n_verts)
            return

        n_osc = self._alternation()
        if n_osc > self._osc_threshold:
            # Hold the fine step for a while rather than for this frame only.
            # Recovery was measured at roughly twenty frames of SUSTAINED
            # small step; one fine frame followed by a coarse one just
            # re-excites the mode and makes no progress.
            self._osc_hold = self._osc_hold_frames
        if self._osc_hold <= 0:
            self._store_vel_prev(self._n_verts)
            self.osc_peak = max(self.osc_peak, n_osc)
            return

        self._osc_hold -= 1
        self.osc_peak = max(self.osc_peak, n_osc)
        n = self._adaptive_substeps
        self._restore_state(self._n_verts)
        sub = dt / n
        # Substeps get the FULL iteration budget. Cutting it looked free --
        # A = M - dt^2 K is far better conditioned at a quarter step, since
        # the stiffness term shrinks sixteenfold -- and measurably is not.
        # At nu = 0.45, cg_iters/4 took the worst det(F) from -38.7 to -12110
        # and inversions from 62 to 745, and cg_iters/2 to -586 and 250, all
        # while the alternation metric still read 0.0 per cent. The
        # oscillation detector cannot see an under-converged solve, so this
        # is left alone and the 4x cost is real.
        for _ in range(n):
            self._step_once(sub, damping, v_max, cg_iters)
        self.substep_total += n
        self.substep_frames += 1
        self._store_vel_prev(self._n_verts)

    def _step_once(self, dt: float, damping: float, v_max: float = 10.0,
                   cg_iters: int = 20):
        nv = self._n_verts
        nt = self._n_tets
        # Per-frame reset happens in FEMMethod.step (the outer entry) so the
        # first-bad tracking spans opening -> step -> orphans.
        self._clear_forces(nv)
        self._fcheck('_clear_forces')
        self._get_force(self._gravity, nv, nt)
        self._fcheck('_get_force (elastic + gravity)')
        if len(self._sa) > 0:
            self._apply_spring_forces(self._sa, self._sb, self._sr, self._sk)
            self._fcheck('_apply_spring_forces (cutting springs)')
        if _TANGENT_TRACE:
            self._reset_tan_diag()
        if self._corotational_tangent:
            self._cache_tangent(nt)
        self._cg(dt, cg_iters)
        if _TANGENT_TRACE:
            self._report_tan_diag()
        self._fcheck('_cg (implicit solve -> velocities)')
        self._apply_fixed(nv)
        self._fcheck('_apply_fixed')
        self._integrate(dt, damping, v_max, nv)
        self._fcheck('_integrate (v damping/clamp -> positions)')

    # ------------------------------------------------------------------
    # Cutting spring interface (mirrors _SpringMassSimulator)
    # ------------------------------------------------------------------

    def extend_springs(self,
                       sa_new: np.ndarray,
                       sb_new: np.ndarray,
                       sr_new: np.ndarray,
                       sk_new: np.ndarray) -> int:
        start = len(self._sa)
        self._sa = np.concatenate([self._sa, sa_new.astype(np.int32)])
        self._sb = np.concatenate([self._sb, sb_new.astype(np.int32)])
        self._sr = np.concatenate([self._sr, sr_new.astype(np.float32)])
        self._sk = np.concatenate([self._sk, sk_new.astype(np.float32)])
        return start

    @ti.kernel
    def _add_vel_scalar(self,
                        indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
                        dx: ti.f32, dy: ti.f32, dz: ti.f32):
        """Add (dx,dy,dz) to velocity[i] for each i in indices -- no CPU sync needed."""
        dv = ti.Vector([dx, dy, dz])
        for k in range(indices.shape[0]):
            j = indices[k]
            self.velocities[j] += dv
