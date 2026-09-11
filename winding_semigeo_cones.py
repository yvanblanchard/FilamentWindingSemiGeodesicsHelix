"""
Semi-geodesic filament-winding solution on a truncated cone.

Based on the constant-slippage formulation used by Y. Ozgen,
"Fiber Winding on Cones and Other Surfaces of Revolution with
Closed-Form Solutions", J. Compos. Mater. 47(24), 3087-3101 (2013).

Requirements:
  numpy
  matplotlib
  pyvista (only for the optional 3-D visualization)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

IMAGE_DIR = os.path.join(os.path.dirname(__file__), "img")
PLOT_2D_PATH = os.path.join(IMAGE_DIR, "Winding_plots.png")
PLOT_3D_PATH = os.path.join(IMAGE_DIR, "Winding_3D.png")

# PyVista is optional: the analytical calculation and 2-D plots work without it.
try:
    import pyvista as pv
    HAVE_PYVISTA = os.environ.get("WINDING_NO_PYVISTA", "0") != "1"
except ImportError:
    HAVE_PYVISTA = False


# ============================================================
# USER INPUTS
# ============================================================

R1 = 0.05       # bottom radius [m]
R2 = 0.10       # top radius [m]
H  = 0.30       # cone height [m]

alpha1 = np.deg2rad(15.0)   # winding angle at z_start [rad]
theta1 = 0.0                # starting mandrel azimuth [rad]

z_start = 0.02              # start position [m]
z_turn  = 0.25              # requested turnaround position [m]

t1 = 1.0                    # relative thickness at start
mu_available = None         # e.g. 0.20; None = do not check friction limit

npts = 2000


# ============================================================
# GEOMETRY
# ============================================================

if not (0.0 <= z_start < H):
    raise ValueError(f"z_start={z_start} must be in [0,H).")

if not (z_start < z_turn <= H):
    raise ValueError(f"z_turn={z_turn} must satisfy z_start < z_turn <= H.")

if not (0.0 < alpha1 < np.pi / 2):
    raise ValueError("alpha1 must be between 0 and 90 degrees.")

if R1 <= 0 or R2 <= 0 or H <= 0:
    raise ValueError("R1, R2 and H must be positive.")

beta = np.arctan((R2 - R1) / H)
sinb = np.sin(beta)
tanb = np.tan(beta)

def radius(z):
    """Cone radius at axial coordinate z."""
    return R1 + (R2 - R1) * z / H

R_start = radius(z_start)
R_turn  = radius(z_turn)


# ============================================================
# OZGEN SEMI-GEODESIC SOLUTION
# ============================================================
#
# For a cone, r'=tan(beta), r''=0 and
#
#   d(alpha)/dz =
#       -r' tan(alpha)/R
#       + f sin(alpha) tan(alpha)/R
#
# where f = k_g/k_n is the constant slippage coefficient.
#
# Integration gives
#
#   sin(alpha(R)) =
#       R0 sin(alpha0) tan(beta)
#       -----------------------------------------
#       R tan(beta) + f sin(alpha0)(R0 - R)
#
# The turnaround alpha=90 deg at R=Rt gives
#
#   f =
#       tan(beta) [Rt - R0 sin(alpha0)]
#       --------------------------------
#       sin(alpha0) [Rt - R0]
#
# ============================================================

s1 = np.sin(alpha1)

f = tanb * (R_turn - R_start * s1) / (s1 * (R_turn - R_start))

# Geodesic is f=0. Its turnaround radius, if it occurs, is R0*sin(alpha0).
R_turn_geo = R_start * s1

# Basic physical/denominator checks
if R_turn <= R_start:
    raise ValueError("Turnaround radius must be greater than the start radius.")

if abs(f) > 1e6:
    raise ValueError("The requested turnaround produces an unrealistically large f.")

if mu_available is not None and abs(f) > mu_available:
    print(
        f"WARNING: |f|={abs(f):.6g} exceeds the available friction "
        f"coefficient mu={mu_available:.6g}."
    )


# ============================================================
# WINDING ANGLE
# ============================================================

def sin_alpha_sg(R):
    """
    Exact constant-slippage semi-geodesic solution on the cone.
    """
    numerator = R_start * s1 * tanb
    denominator = R * tanb + f * s1 * (R_start - R)

    s = numerator / denominator
    return np.clip(s, -1.0, 1.0)


def alpha_sg(R):
    return np.arcsin(sin_alpha_sg(np.asarray(R)))


def sin_alpha_geo(R):
    """
    Clairaut relation for the cone:
        R sin(alpha) = constant.
    """
    return np.clip(s1 * R_start / np.asarray(R), -1.0, 1.0)


def alpha_geo(R):
    return np.arcsin(sin_alpha_geo(R))


# ============================================================
# MANDREL ANGLE
# ============================================================
#
# Exact kinematic relation:
#
#   dtheta/dR = tan(alpha)/(R sin(beta))
#
# For the semi-geodesic cone solution:
#
#   dtheta = - d(alpha) /
#            [sin(beta) (1 - a sin(alpha))]
#
# where
#
#   a = f / tan(beta).
#
# This is integrated analytically through a tangent-half-angle
# primitive. This avoids the numerical singularity of tan(alpha)
# at alpha=90 degrees.
# ============================================================

def _I_alpha(alpha, a):
    """
    Primitive of 1/(1 - a*sin(alpha)) d(alpha).

    Returns a continuous local primitive suitable for the normal
    winding-angle range alpha1 <= alpha <= pi/2.

    For |a| < 1:
        I = 2/sqrt(1-a^2) atan((tan(alpha/2)-a)/sqrt(1-a^2))

    For |a| > 1:
        I = 1/sqrt(a^2-1) ln |(tan(alpha/2)-a-sqrt(a^2-1)) /
                               (tan(alpha/2)-a+sqrt(a^2-1))|

    The a=1 case is the limiting logarithmic case.
    """
    alpha = np.asarray(alpha, dtype=float)
    t = np.tan(alpha / 2.0)
    eps = 1e-12

    if abs(a) < 1.0 - eps:
        q = np.sqrt(1.0 - a*a)
        return 2.0 / q * np.arctan((t - a) / q)

    if abs(a) > 1.0 + eps:
        q = np.sqrt(a*a - 1.0)
        num = t - a - q
        den = t - a + q
        return (1.0 / q) * np.log(np.abs(num / den))

    # Limiting case |a| = 1.
    # For a=+1:
    # integral = tan(alpha/2) + 1/(tan(alpha/2)-1)
    # For a=-1:
    # integral = tan(alpha/2) - 1/(tan(alpha/2)+1)
    if a > 0:
        u = t - 1.0
        return t + 1.0 / u
    else:
        u = t + 1.0
        return t - 1.0 / u


a_friction = f / tanb


def theta_sg(R):
    """
    Exact cumulative mandrel azimuth for the semi-geodesic path.
    """
    a = alpha_sg(R)
    return theta1 - (
        _I_alpha(a, a_friction) -
        _I_alpha(alpha1, a_friction)
    ) / sinb


# For the geodesic, f=0 and therefore:
#
#   theta = theta1 - (alpha-alpha1)/sin(beta)
#
# under the sign convention used by the equations above.
def theta_geo(R):
    a = alpha_geo(R)
    return theta1 - (a - alpha1) / sinb


# ============================================================
# THICKNESS
# ============================================================

def thickness_sg(R, t0=t1):
    """
    Thickness from the analytical area/coverage relation:
        t/t0 = R0*cos(alpha0) / [R*cos(alpha)].
    """
    sin_a = sin_alpha_sg(R)
    cos_a = np.sqrt(np.maximum(0.0, 1.0 - sin_a**2))
    numerator = t0 * R_start * np.cos(alpha1)
    return np.divide(
        numerator,
        np.asarray(R) * cos_a,
        out=np.full_like(cos_a, np.inf, dtype=float),
        where=cos_a > 0.0,
    )


def thickness_geo(R, t0=t1):
    sin_a = sin_alpha_geo(R)
    cos_a = np.sqrt(np.maximum(0.0, 1.0 - sin_a**2))
    numerator = t0 * R_start * np.cos(alpha1)
    return np.divide(
        numerator,
        np.asarray(R) * cos_a,
        out=np.full_like(cos_a, np.inf, dtype=float),
        where=cos_a > 0.0,
    )


# ============================================================
# PATH ARRAYS
# ============================================================

# Use the requested turnaround exactly as the final point.
z_sg = np.linspace(z_start, z_turn, npts)
R_sg = radius(z_sg)

# The Clairaut turnaround lies at a smaller radius than the start for
# alpha1 < 90 degrees, so it is behind this increasing-z path.
if R_start < R_turn_geo < R2:
    z_turn_geo = H * (R_turn_geo - R1) / (R2 - R1)
    z_geo = np.linspace(z_start, z_turn_geo, npts)
else:
    z_turn_geo = None
    z_geo = np.linspace(z_start, H, npts)

R_geo = radius(z_geo)

a_sg = alpha_sg(R_sg)
a_geo = alpha_geo(R_geo)

theta_sg_arr = theta_sg(R_sg)
theta_geo_arr = theta_geo(R_geo)

t_sg = thickness_sg(R_sg)
t_geo = thickness_geo(R_geo)

# Cartesian coordinates
x_sg = R_sg * np.cos(theta_sg_arr)
y_sg = R_sg * np.sin(theta_sg_arr)

x_geo = R_geo * np.cos(theta_geo_arr)
y_geo = R_geo * np.sin(theta_geo_arr)


# ============================================================
# MACHINE-USEFUL QUANTITIES
# ============================================================

# For a cone:
#
#   dtheta/dz = tan(alpha)/(R*cos(beta))
#
# If axial carriage speed is vz, then:
#
#   omega_mandrel = vz * dtheta/dz
#
# The ratio omega/vz is therefore directly available here.
dtheta_dz_sg = np.tan(a_sg) / (R_sg * np.cos(beta))
dtheta_dz_geo = np.tan(a_geo) / (R_geo * np.cos(beta))

# Avoid reporting the floating-point tan(pi/2) artifact at the final point.
# The true dtheta/dz tends to +infinity as alpha -> 90 deg.
if len(dtheta_dz_sg):
    dtheta_dz_sg[-1] = np.inf

if len(dtheta_dz_geo):
    if np.isclose(a_geo[-1], np.pi/2, atol=1e-10):
        dtheta_dz_geo[-1] = np.inf


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 70)
print("CORRECTED SEMI-GEODESIC FILAMENT WINDING ON A CONE")
print("=" * 70)

print(f"R1              = {R1*1e3:.3f} mm")
print(f"R2              = {R2*1e3:.3f} mm")
print(f"H               = {H*1e3:.3f} mm")
print(f"beta            = {np.rad2deg(beta):.6f} deg")

print(f"\nz_start         = {z_start*1e3:.3f} mm")
print(f"R_start         = {R_start*1e3:.6f} mm")
print(f"alpha_start     = {np.rad2deg(alpha1):.6f} deg")

print(f"\nz_turn          = {z_turn*1e3:.3f} mm")
print(f"R_turn          = {R_turn*1e3:.6f} mm")

print("\nSemi-geodesic:")
print(f"f = k_g/k_n     = {f:.9f}")
print(f"f/tan(beta)     = {a_friction:.9f}")
print(f"alpha(z_turn)   = {np.rad2deg(a_sg[-1]):.9f} deg")
print(f"theta_turn-theta1 = {np.rad2deg(theta_sg_arr[-1]-theta1):.6f} deg")
print(f"turns to turn    = {(theta_sg_arr[-1]-theta1)/(2*np.pi):.6f}")

print("\nGeodesic:")
print(f"R_turn,geo      = {R_turn_geo*1e3:.6f} mm")
if z_turn_geo is not None:
    print(f"z_turn,geo      = {z_turn_geo*1e3:.6f} mm")
else:
    print("No geodesic turnaround in the increasing-z direction.")
print(f"theta end-theta1 = {np.rad2deg(theta_geo_arr[-1]-theta1):.6f} deg")

if mu_available is not None:
    print("\nFriction check:")
    print(f"available mu     = {mu_available:.6f}")
    print(f"required |f|     = {abs(f):.6f}")
    print(f"NO-SLIP feasible = {abs(f) <= mu_available}")

print("=" * 70)


# ============================================================
# 2-D PLOTS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Winding angle
axes[0].plot(z_sg * 1e3, np.rad2deg(a_sg),
             label=f"Semi-geodesic, f={f:.4f}")
axes[0].plot(z_geo * 1e3, np.rad2deg(a_geo),
             "k--", label="Geodesic, f=0")
axes[0].axvline(z_start * 1e3, linestyle=":")
axes[0].axvline(z_turn * 1e3, linestyle=":")
axes[0].set_xlabel("z [mm]")
axes[0].set_ylabel("Winding angle alpha [deg]")
axes[0].set_title("Winding angle")
axes[0].grid(True)
axes[0].legend()

# Thickness
relative_t_sg = t_sg / t1
relative_t_sg[~np.isfinite(relative_t_sg)] = np.nan

axes[1].plot(z_sg * 1e3, relative_t_sg,
             label="Semi-geodesic")
axes[1].plot(z_geo * 1e3, t_geo / t1,
             "k--", label="Geodesic")
axes[1].axvline(z_start * 1e3, linestyle=":")
axes[1].axvline(z_turn * 1e3, linestyle=":")
axes[1].set_xlabel("z [mm]")
axes[1].set_ylabel("Relative thickness t/t1")
axes[1].set_title("Thickness")
axes[1].set_ylim(bottom=0)
axes[1].grid(True)
axes[1].legend()

# Mandrel azimuth
axes[2].plot(z_sg * 1e3,
             np.rad2deg(theta_sg_arr - theta1),
             label="Semi-geodesic")
axes[2].plot(z_geo * 1e3,
             np.rad2deg(theta_geo_arr - theta1),
             "k--", label="Geodesic")
axes[2].set_xlabel("z [mm]")
axes[2].set_ylabel("Mandrel rotation theta-theta1 [deg]")
axes[2].set_title("Mandrel rotation")
axes[2].grid(True)
axes[2].legend()

plt.tight_layout()
fig.savefig(PLOT_2D_PATH, dpi=200, bbox_inches="tight")
plt.show()


# ============================================================
# OPTIONAL 3-D PLOT
# ============================================================

if HAVE_PYVISTA:
    theta_cone = np.linspace(0, 2*np.pi, 60)
    z_cone = np.linspace(0, H, 30)
    Z_cone, TH_cone = np.meshgrid(z_cone, theta_cone)
    R_cone = radius(Z_cone)

    cone = pv.StructuredGrid(
        R_cone * np.cos(TH_cone),
        R_cone * np.sin(TH_cone),
        Z_cone,
    )

    def make_polyline(x, y, z):
        pts = np.column_stack([x, y, z])
        n = len(pts)
        if n < 2:
            return pv.PolyData(pts)
        lines = np.array([[2, i, i+1] for i in range(n-1)]).flatten()
        return pv.PolyData(pts, lines=lines)

    poly_sg = make_polyline(x_sg, y_sg, z_sg)
    poly_geo = make_polyline(x_geo, y_geo, z_geo)

    plotter = pv.Plotter(window_size=(1400, 900))
    plotter.add_mesh(
        cone, style="wireframe", color="#607d8b", opacity=0.6, label="Cone"
    )
    plotter.add_mesh(
        poly_sg, color="#0072b2", line_width=4, label="Semi-geodesic"
    )
    plotter.add_mesh(
        poly_geo, color="#d55e00", line_width=3, label="Geodesic"
    )

    plotter.show_axes()
    plotter.add_legend(bcolor="white", border=True)
    plotter.screenshot(PLOT_3D_PATH)
    plotter.show()
else:
    print("\nPyVista not installed: 3-D plot skipped.")