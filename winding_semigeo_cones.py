# Winding path on truncated cone: semi-geodesic vs geodesic comparison
# Semi-geodesic relations from:
# Y. Ozgen, "Fiber Winding on Cones and Other Surfaces of Revolution
#  with Closed-Form Solutions", J. Compos. Mater. 2013, 47(24): 3087-3101.
# DOI: 10.1177/0021998313490374
#
# Semi-geodesic: slippage coefficient f is solved analytically so that
# the turnaround (alpha = 90 deg) falls at the user-defined axial position
# z_turn, starting from user-defined z_start.
# The geodesic path (f = 0) is kept for comparison.
#
# Author: Y. Blanchard, 2025.

import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv

# ------------------------------
# Geometry and winding parameters
# ------------------------------
R1 = 0.05     # bottom radius (m)
R2 = 0.10     # top radius (m)
H  = 0.30     # cone height (m)

alpha1  = np.deg2rad(15.0)   # winding angle at z = z_start
theta1  = 0.0                # starting mandrel angle (rad)
z_start = 0.02               # axial start position of the winding path (m)
z_turn  = 0.25               # target axial position for turnaround (alpha = 90 deg) (m)

# ------------------------------
# Derived cone geometry
# ------------------------------
beta = np.arctan((R2 - R1) / H)   # semi-vertical angle of the cone
sinb = np.sin(beta)

# --- Input validation ---
if not (0.0 <= z_start < H):
    raise ValueError(f"z_start = {z_start} m must be in [0, H={H}).")
if not (z_start < z_turn <= H):
    raise ValueError(f"z_turn = {z_turn} m must satisfy z_start < z_turn <= H={H}.")

# Reference radii
R_start = R1 + (R2 - R1) * (z_start / H)   # cone radius at z_start
R_turn  = R1 + (R2 - R1) * (z_turn  / H)   # cone radius at turnaround

# ------------------------------
# Solve for slippage coefficient f (semi-geodesic only).
#
# Semi-geodesic law on a cone (Ozgen):
#   sin(alpha(R)) = sin(alpha1) * (R / R_start)^k,   k = (1 - f) / sinb
#
# Turnaround condition  sin(alpha_turn) = 1:
#   sin(alpha1) * (R_turn / R_start)^k = 1
#   => k = ln(1 / sin(alpha1)) / ln(R_turn / R_start)
#   => f = 1 - k * sinb
# ------------------------------
k_sg = np.log(1.0 / np.sin(alpha1)) / np.log(R_turn / R_start)
f    = 1.0 - k_sg * sinb

# Geodesic (f = 0) exponent: k_geo = 1 / sinb
k_geo = 1.0 / sinb

print(f"Cone      : R1 = {R1*1e3:.1f} mm,  R2 = {R2*1e3:.1f} mm,  H = {H*1e3:.0f} mm")
print(f"z_start   : {z_start*1e3:.1f} mm  =>  R_start = {R_start*1e3:.3f} mm")
print(f"alpha1    : {np.rad2deg(alpha1):.2f} deg  at  z = z_start")
print(f"z_turn    : {z_turn*1e3:.1f} mm  =>  R_turn  = {R_turn*1e3:.3f} mm")
print(f"Solved    : f = {f:.5f},  k_sg  = {k_sg:.5f}")
print(f"Geodesic  : f = 0,      k_geo = {k_geo:.5f}")


# ------------------------------
# Semi-geodesic winding functions
# (winding angle measured from meridian / axial direction)
#
# sin(alpha(R)) = sin(alpha1) * (R / R_start)^k_sg
# theta(R)      = theta1 + (alpha(R) - alpha1) / (k_sg * sinb)
#   [derived by substituting dR = R cos(alpha) dalpha / (k sin(alpha))
#    into dtheta = tan(alpha) dR / (R sinb), which gives dtheta = dalpha / (k sinb)]
# ------------------------------
def sin_alpha_sg(R):
    return np.clip(np.sin(alpha1) * (R / R_start) ** k_sg, 0.0, 1.0)

def alpha_sg(R):
    return np.arcsin(sin_alpha_sg(R))

def theta_sg(R):
    return theta1 + (alpha_sg(R) - alpha1) / (k_sg * sinb)

def thickness_sg(R, t1=1.0):
    a = alpha_sg(R)
    return t1 * (np.cos(a) / np.cos(alpha1)) * (np.sin(alpha1) / np.sin(a))


# ------------------------------
# Geodesic winding functions  (f = 0, for comparison)
# sin(alpha(R)) = sin(alpha1) * (R / R_start)^k_geo   [Clairaut on unrolled cone]
# theta(R)      = theta1 + (alpha_geo(R) - alpha1) / (k_geo * sinb)
# ------------------------------
def sin_alpha_geo(R):
    return np.clip(np.sin(alpha1) * (R / R_start) ** k_geo, 0.0, 1.0)

def alpha_geo(R):
    return np.arcsin(sin_alpha_geo(R))

def theta_geo(R):
    return theta1 + (alpha_geo(R) - alpha1) / (k_geo * sinb)

def thickness_geo(R, t1=1.0):
    a = alpha_geo(R)
    return t1 * (np.cos(a) / np.cos(alpha1)) * (np.sin(alpha1) / np.sin(a))


# ------------------------------
# Build discretized winding paths (from z_start onward)
# ------------------------------
def truncate_at_turnaround(z_arr, R_arr, alpha_func, threshold_deg=89.99):
    angles = alpha_func(R_arr)
    idx = np.where(angles >= np.deg2rad(threshold_deg))[0]
    if len(idx) > 0:
        return z_arr[:idx[0] + 1], R_arr[:idx[0] + 1]
    return z_arr, R_arr


npts   = 2000
z_full = np.linspace(z_start, H, npts)
R_full = R1 + (R2 - R1) * (z_full / H)

z_sg,       R_sg       = truncate_at_turnaround(z_full, R_full, alpha_sg)
z_geo_path, R_geo_path = truncate_at_turnaround(z_full, R_full, alpha_geo)

print(f"\nSemi-geodesic turnaround : z = {z_sg[-1]*1e3:.2f} mm,  "
      f"alpha = {np.rad2deg(alpha_sg(R_sg[-1])):.2f} deg")
if len(z_geo_path) < len(z_full):
    print(f"Geodesic turnaround      : z = {z_geo_path[-1]*1e3:.2f} mm,  "
          f"alpha = {np.rad2deg(alpha_geo(R_geo_path[-1])):.2f} deg")
else:
    print("Geodesic : no turnaround within cone height")

# Evaluate angles, thickness, and mandrel angles
a_sg_arr      = alpha_sg(R_sg)
a_geo_arr     = alpha_geo(R_geo_path)
t_sg_arr      = thickness_sg(R_sg)
t_geo_arr     = thickness_geo(R_geo_path)
theta_sg_arr  = theta_sg(R_sg)
theta_geo_arr = theta_geo(R_geo_path)

# 3-D Cartesian coordinates
x_sg  = R_sg       * np.cos(theta_sg_arr)
y_sg  = R_sg       * np.sin(theta_sg_arr)
x_geo = R_geo_path * np.cos(theta_geo_arr)
y_geo = R_geo_path * np.sin(theta_geo_arr)


# ------------------------------
# Matplotlib: alpha(z) and thickness plots
# ------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(z_sg * 1e3, np.rad2deg(a_sg_arr),
         label=f"Semi-geodesic  f = {f:.4f}")
ax1.plot(z_geo_path * 1e3, np.rad2deg(a_geo_arr),
         "k--", label="Geodesic  f = 0")
ax1.axvline(z_start * 1e3, color="g", linestyle=":", linewidth=1.2,
            label=f"z_start = {z_start*1e3:.0f} mm")
ax1.axvline(z_turn * 1e3, color="r", linestyle=":", linewidth=1.2,
            label=f"z_turn = {z_turn*1e3:.0f} mm")
ax1.set_xlabel("z (mm)")
ax1.set_ylabel("Winding angle alpha (deg)")
ax1.set_title("Winding angle along cone height")
ax1.legend()
ax1.grid(True)

ax2.plot(z_sg * 1e3, t_sg_arr,
         label=f"Semi-geodesic  f = {f:.4f}")
ax2.plot(z_geo_path * 1e3, t_geo_arr,
         "k--", label="Geodesic  f = 0")
ax2.axvline(z_start * 1e3, color="g", linestyle=":", linewidth=1.2,
            label=f"z_start = {z_start*1e3:.0f} mm")
ax2.axvline(z_turn * 1e3, color="r", linestyle=":", linewidth=1.2,
            label=f"z_turn = {z_turn*1e3:.0f} mm")
ax2.set_xlabel("z (mm)")
ax2.set_ylabel("Relative thickness t/t1")
ax2.set_title("Thickness variation along cone height")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()


# ------------------------------
# PyVista: 3-D polyline on cone with dimension rulers and bounding grid
# ------------------------------
theta_cone         = np.linspace(0, 2 * np.pi, 50)
z_cone             = np.linspace(0, H, 20)
Z_cone, Th_cone    = np.meshgrid(z_cone, theta_cone)
R_cone             = R1 + (R2 - R1) * (Z_cone / H)
cone               = pv.StructuredGrid(R_cone * np.cos(Th_cone),
                                       R_cone * np.sin(Th_cone),
                                       Z_cone)


def make_polyline(x, y, z):
    pts   = np.column_stack([x, y, z])
    n     = len(pts)
    if n < 2:
        return pv.PolyData(pts)
    lines = np.array([[2, i, i + 1] for i in range(n - 1)]).flatten()
    return pv.PolyData(pts, lines=lines)


polyline_sg  = make_polyline(x_sg,  y_sg,  z_sg)
polyline_geo = make_polyline(x_geo, y_geo, z_geo_path)

# --- Marker rings at z_start and z_turn ---
theta_ring = np.linspace(0, 2 * np.pi, 100)

def make_ring(z_val, R_val):
    pts   = np.column_stack([R_val * np.cos(theta_ring),
                             R_val * np.sin(theta_ring),
                             np.full(100, z_val)])
    lines = np.array([[2, i, i + 1] for i in range(99)]).flatten()
    return pv.PolyData(pts, lines=lines)

ring_start = make_ring(z_start, R_start)
ring_turn  = make_ring(z_turn,  R_turn)

# Ruler placement: offset radially beyond the cone
ruler_r = R2 * 1.35

plotter = pv.Plotter()

plotter.add_mesh(cone, color="lightgray", style="wireframe",
                 opacity=0.6, label="Cone Surface")
plotter.add_mesh(polyline_sg,  color="red",  line_width=3,
                 label=f"Semi-geodesic (f={f:.4f})")
plotter.add_mesh(polyline_geo, color="blue", line_width=3,
                 label="Geodesic (f=0)")
plotter.add_mesh(ring_start, color="green",  line_width=2,
                 label=f"z_start={z_start*1e3:.0f} mm")
plotter.add_mesh(ring_turn,  color="orange", line_width=2,
                 label=f"z_turn={z_turn*1e3:.0f} mm")

# Height ruler (along z-axis, offset in x)
plotter.add_ruler(
    pointa=[ruler_r, 0.0, 0.0],
    pointb=[ruler_r, 0.0, H],
    title=f"H={H*1e3:.0f} mm",
    number_labels=4,
    label_format="%.3f m",
)

# Bottom radius ruler (at z=0, offset in z)
plotter.add_ruler(
    pointa=[0.0,  0.0, -ruler_r * 0.22],
    pointb=[R1,   0.0, -ruler_r * 0.22],
    title=f"R1={R1*1e3:.0f} mm",
    number_labels=2,
    label_format="%.3f m",
)

# Top radius ruler (at z=H, offset in z)
plotter.add_ruler(
    pointa=[0.0,  0.0, H + ruler_r * 0.22],
    pointb=[R2,   0.0, H + ruler_r * 0.22],
    title=f"R2={R2*1e3:.0f} mm",
    number_labels=2,
    label_format="%.3f m",
)

# Bounding box grid with tick labels
plotter.show_bounds(
    grid="back",
    location="outer",
    all_edges=True,
    fmt="%.3f m",
    xtitle="X (m)",
    ytitle="Y (m)",
    ztitle="Z (m)",
    font_size=8,
    bold=False,
)

plotter.add_legend()
plotter.show_axes()
plotter.add_title(
    f"Fiber Winding on Cone  |  alpha1={np.rad2deg(alpha1):.0f} deg  "
    f"z_start={z_start*1e3:.0f} mm  z_turn={z_turn*1e3:.0f} mm"
)
plotter.show()
