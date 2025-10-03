# Winding path on truncated cone: semi-geodesic and geodesic comparison
# Using closed-form expressions from:
# Y. Özgen, "Fiber Winding on Cones and Other Surfaces of Revolution
#  with Closed-Form Solutions", J. Compos. Mater. 2013, 47(24): 3087-3101.
# DOI: 10.117 7/0021998313490374
# Author: Y. Blanchard, 2025.

import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv

# ------------------------------
# Geometry and winding parameters
# ------------------------------
R1 = 0.05     # bottom radius (m)
R2 = 0.10     # top radius (m)
H = 0.3      # cone height (m)
f = 0.2       # slippage tendency (semi-geodesic, f=0 -> geodesic)

# Derived geometry
beta = np.arctan((R2 - R1) / H)        # semi-vertical angle of the cone
sinb = np.sin(beta)

# Reference values at bottom edge
alpha1 = np.deg2rad(15.0)  # initial winding angle at bottom (example)
theta1 = 0.0               # starting mandrel angle

# Exponent for closed-form formula
k = (1 - f) / sinb

# ------------------------------
# Functions for semi-geodesic winding
# ------------------------------
def tan_alpha(R):
    """Tan of winding angle alpha(R) from semi-geodesic relation."""
    return f + (1 - f) * (R / R1) ** k

def alpha(R):
    return np.arctan(tan_alpha(R))

def theta(R):
    """Mandrel rotation angle (radians) from closed-form expression."""
    return theta1 + (R / R1) ** k - 1 + (f / sinb) * np.log(R / R1)

def thickness(R, t1=1.0):
    """Relative laminate thickness variation from Özgen’s relation."""
    a = alpha(R)
    return t1 * (np.cos(a) / np.cos(alpha1)) * (np.sin(alpha1) / np.sin(a))

# ------------------------------
# Build discretized winding path
# ------------------------------
def find_turnaround_point(z_full, R_full, alpha_func, max_angle_deg=90.0):
    """Find the point where winding angle reaches maximum value (turnaround)."""
    max_angle_rad = np.deg2rad(max_angle_deg)
    angles = alpha_func(R_full)

    # Find first index where angle exceeds maximum
    turnaround_idx = np.where(angles >= max_angle_rad)[0]

    if len(turnaround_idx) > 0:
        # Truncate at turnaround point
        idx = turnaround_idx[0]
        return z_full[:idx+1], R_full[:idx+1]
    else:
        # No turnaround within the cone height
        return z_full, R_full

npts = 2000
z_full = np.linspace(0, H, npts)
R_full = R1 + (R2 - R1) * (z_full / H)  # linear radius variation

# Find turnaround points for both paths
z_sg, R_sg = find_turnaround_point(z_full, R_full, alpha)
z_geo, R_geo = find_turnaround_point(z_full, R_full, lambda R: np.arctan((R / R1) ** (1/sinb)))

# Print turnaround information
if len(z_sg) < len(z_full):
    print(f"Semi-geodesic turnaround at z = {z_sg[-1]:.4f} m, R = {R_sg[-1]:.4f} m, α = {np.rad2deg(alpha(R_sg[-1])):.1f}°")
else:
    print("Semi-geodesic: No turnaround within cone height")

if len(z_geo) < len(z_full):
    print(f"Geodesic turnaround at z = {z_geo[-1]:.4f} m, R = {R_geo[-1]:.4f} m, α = {np.rad2deg(np.arctan((R_geo[-1] / R1) ** (1/sinb))):.1f}°")
else:
    print("Geodesic: No turnaround within cone height")

# Calculate angles for plotting
a_sg = alpha(R_sg)
a_geo = np.arctan((R_geo / R1) ** (1/sinb))

# Mandrel angle for semi-geodesic
theta_vals_sg = theta(R_sg)

# Cartesian coordinates of the fiber path (semi-geodesic)
x_sg = R_sg * np.cos(theta_vals_sg)
y_sg = R_sg * np.sin(theta_vals_sg)

# Calculate geodesic path (f=0 case)
def theta_geodesic(R):
    """Mandrel rotation angle for pure geodesic (f=0)."""
    return theta1 + (R / R1) ** (1/sinb) - 1

theta_geo = theta_geodesic(R_geo)
x_geo = R_geo * np.cos(theta_geo)
y_geo = R_geo * np.sin(theta_geo)

# ------------------------------
# Matplotlib: alpha(z) and thickness plots
# ------------------------------
# Calculate thickness for both paths
t_sg = thickness(R_sg)
t_geo = thickness(R_geo)

# Create subplots for winding angle and thickness
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Winding angle plot
ax1.plot(z_sg * 1000, np.rad2deg(a_sg), label=f"Semi-geodesic f={f}")
ax1.plot(z_geo * 1000, np.rad2deg(a_geo), 'k--', label="Geodesic f=0")
ax1.set_xlabel("z (mm)")
ax1.set_ylabel("Winding angle α (deg)")
ax1.set_title("Winding angle along cone height")
ax1.legend()
ax1.grid(True)

# Thickness plot
ax2.plot(z_sg * 1000, t_sg, label=f"Semi-geodesic f={f}")
ax2.plot(z_geo * 1000, t_geo, 'k--', label="Geodesic f=0")
ax2.set_xlabel("z (mm)")
ax2.set_ylabel("Relative thickness t/t₁")
ax2.set_title("Thickness variation along cone height")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------
# PyVista: 3D polyline on cone
# ------------------------------
# Build cone surface (for visualization)
# Create a truncated cone with correct bottom and top radii
theta_cone = np.linspace(0, 2*np.pi, 50)
z_cone = np.linspace(0, H, 20)
Z_cone, Theta_cone = np.meshgrid(z_cone, theta_cone)
R_cone = R1 + (R2 - R1) * (Z_cone / H)
X_cone = R_cone * np.cos(Theta_cone)
Y_cone = R_cone * np.sin(Theta_cone)

# Create structured grid for the cone surface
cone = pv.StructuredGrid(X_cone, Y_cone, Z_cone)

# Polyline of semi-geodesic fiber path
points_sg = np.column_stack([x_sg, y_sg, z_sg])
nline_sg = len(points_sg)
if nline_sg > 1:
    # Create line cells connecting consecutive points
    lines_sg = []
    for i in range(nline_sg - 1):
        lines_sg.append([2, i, i + 1])  # [num_points_in_line, point1_idx, point2_idx]

    # Convert to appropriate format for PyVista
    lines_sg = np.array(lines_sg).flatten()
    polyline_sg = pv.PolyData(points_sg, lines=lines_sg)
else:
    polyline_sg = pv.PolyData(points_sg)

# Polyline of geodesic fiber path
points_geo = np.column_stack([x_geo, y_geo, z_geo])
nline_geo = len(points_geo)
if nline_geo > 1:
    # Create line cells connecting consecutive points
    lines_geo = []
    for i in range(nline_geo - 1):
        lines_geo.append([2, i, i + 1])  # [num_points_in_line, point1_idx, point2_idx]

    # Convert to appropriate format for PyVista
    lines_geo = np.array(lines_geo).flatten()
    polyline_geo = pv.PolyData(points_geo, lines=lines_geo)
else:
    polyline_geo = pv.PolyData(points_geo)

# Create and setup plotter
plotter = pv.Plotter()
plotter.add_mesh(cone, color="lightgray", style="wireframe", opacity=0.6, label="Cone Surface")

# Add semi-geodesic path
if nline_sg > 1:
    plotter.add_mesh(polyline_sg, color="red", line_width=3, label=f"Semi-geodesic (f={f})")
else:
    plotter.add_mesh(polyline_sg, color="red", point_size=5, render_points_as_spheres=True, label=f"Semi-geodesic (f={f})")

# Add geodesic path
if nline_geo > 1:
    plotter.add_mesh(polyline_geo, color="blue", line_width=3, label="Geodesic (f=0)")
else:
    plotter.add_mesh(polyline_geo, color="blue", point_size=5, render_points_as_spheres=True, label="Geodesic (f=0)")

plotter.add_legend()
plotter.show_axes()
plotter.add_title("Fiber Winding Paths on Truncated Cone")
plotter.show()
