"""Implicit penalty contact configuration (init(contact="implicit") or init(contact=ImplicitContact(...))).

Replaces NablaEngine's per-substep MuJoCo contact solve with one smooth backward-Euler Newton step per control step
(forest engine only; the default contact="mujoco" path is bitwise unchanged).
"""
from dataclasses import dataclass

__all__ = ("ImplicitContact", "as_contact")


@dataclass(frozen=True)
class ImplicitContact:
    """Parameters of the implicit penalty contact solver (Stage 1 defaults: k=1e4 N/m, delta=0.5 mm, zeta=1.0).

    Args:
        k: Normal contact penalty stiffness (N/m).
        delta: Half-width of the C1 normal penetration ramp s(phi) over [-delta, delta] (m).
        zeta: Critical damping ratio (c = 2 * zeta * sqrt(k * m_eff)).
        kt_ratio: Ratio k_t / k of tangential anchor spring stiffness to normal stiffness.
        klim: Joint-limit penalty stiffness (N/m or N*m/rad).
        delta_lim: Half-width of the C1 joint-limit ramp (m or rad).
        dm: Extra frozen-geometry collision detection margin beyond delta (m).
        friction: Tangential friction model: "anchor" (softly capped tangential spring carried in warm) or "reg"
            (velocity-regularized Coulomb).
        eps: Slip velocity regularization (m/s) when friction="reg".
        anchor_tol: Spatial matching radius (m) for carrying friction anchors across steps.
        couple: Forward Newton linear solver coupling: "lu" (exact coupled asymmetric H via warp-parallel LU,
            matching Stage 1), "dc1" (SPD Cholesky + 1-step normal-tangent defect correction), or "sym" (SPD Cholesky
            without normal-tangent coupling in forward H; backward IFT always uses exact coupled H^T).
        armijo: Armijo line-search sufficient decrease parameter.
        max_ls: Maximum backtracking trials per Newton iteration (1 = no backtracking).
        bwd_mode: Backward differentiation mode: "ift" (implicit function theorem at v*, one transposed LU solve) or
            "unroll" (exact differentiation through the frozen-geometry Newton iterations, for Stage 3 gradient checks).
        adj_meff: Differentiate m_eff = 1/(J_n M^-1 J_n^T) w.r.t. q_pred in the backward pass (0: treat m_eff as
            constant of the step; 1: include d(m_eff)/dq_pred).
    """
    k: float = 1e4
    delta: float = 5e-4
    zeta: float = 1.0
    kt_ratio: float = 1.0
    klim: float = 1e3
    delta_lim: float = 5e-3
    dm: float = 5e-3
    friction: str = "anchor"
    eps: float = 1e-2
    anchor_tol: float = 2e-3
    couple: str = "lu"
    armijo: float = 1e-4
    max_ls: int = 8
    bwd_mode: str = "ift"
    adj_meff: int = 0

    def __post_init__(self):
        if not (self.k > 0.0):
            raise ValueError(f"ImplicitContact.k must be > 0, got {self.k}")
        if not (self.delta > 0.0):
            raise ValueError(f"ImplicitContact.delta must be > 0, got {self.delta}")
        if not (self.zeta >= 0.0):
            raise ValueError(f"ImplicitContact.zeta must be >= 0, got {self.zeta}")
        if not (self.kt_ratio > 0.0):
            raise ValueError(f"ImplicitContact.kt_ratio must be > 0, got {self.kt_ratio}")
        if not (self.klim >= 0.0):
            raise ValueError(f"ImplicitContact.klim must be >= 0, got {self.klim}")
        if not (self.delta_lim > 0.0):
            raise ValueError(f"ImplicitContact.delta_lim must be > 0, got {self.delta_lim}")
        if not (self.dm >= 0.0):
            raise ValueError(f"ImplicitContact.dm must be >= 0, got {self.dm}")
        if self.friction not in ("anchor", "reg"):
            raise ValueError(f"ImplicitContact.friction must be 'anchor' or 'reg', got {self.friction!r}")
        if not (self.eps > 0.0):
            raise ValueError(f"ImplicitContact.eps must be > 0, got {self.eps}")
        if not (self.anchor_tol > 0.0):
            raise ValueError(f"ImplicitContact.anchor_tol must be > 0, got {self.anchor_tol}")
        if self.couple not in ("lu", "dc1", "sym"):
            raise ValueError(f"ImplicitContact.couple must be 'lu', 'dc1', or 'sym', got {self.couple!r}")
        if not (0.0 <= self.armijo < 1.0):
            raise ValueError(f"ImplicitContact.armijo must be in [0, 1), got {self.armijo}")
        if not (1 <= int(self.max_ls) <= 16):
            raise ValueError(f"ImplicitContact.max_ls must be in 1..16, got {self.max_ls}")
        if self.bwd_mode not in ("ift", "unroll"):
            raise ValueError(f"ImplicitContact.bwd_mode must be 'ift' or 'unroll', got {self.bwd_mode!r}")
        if self.bwd_mode != "ift":
            raise NotImplementedError("ImplicitContact.bwd_mode='unroll' is not implemented yet (use 'ift')")
        if int(self.adj_meff) not in (0, 1):
            raise ValueError(f"ImplicitContact.adj_meff must be 0 or 1, got {self.adj_meff}")
        if int(self.adj_meff) != 0:
            raise NotImplementedError("ImplicitContact.adj_meff=1 is not implemented yet (use 0)")

    @property
    def margin_shift(self):
        """Extra collision detection margin (m) added to pair_margin: delta + dm."""
        return float(self.delta) + float(self.dm)

    def key(self):
        return (
            "implicit", float(self.k), float(self.delta), float(self.zeta), float(self.kt_ratio),
            float(self.klim), float(self.delta_lim), float(self.dm), self.friction, float(self.eps),
            float(self.anchor_tol), self.couple, float(self.armijo), int(self.max_ls), self.bwd_mode,
            int(self.adj_meff),
        )


def as_contact(contact):
    """Resolve init(contact=...): 'mujoco' / None -> None; 'implicit' -> ImplicitContact(); or ImplicitContact."""
    if contact is None or contact == "mujoco":
        return None
    if contact == "implicit":
        return ImplicitContact()
    if isinstance(contact, ImplicitContact):
        return contact
    raise ValueError(f"contact={contact!r}: expected 'mujoco', 'implicit', or an ImplicitContact instance")
