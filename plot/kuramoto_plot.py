import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import matplotlib.patheffects as pe

OUT_DIR = "../figures"
os.makedirs(OUT_DIR, exist_ok=True)

def create_arc_arrow_polygon(x, y, r, t, t1, t2):
    """
    Generate a perfect arc arrow polygon using pure geometric calculation.
    Solves issues in traditional methods such as broken joints, misalignment,
    and deformation when combining arcs and arrows.
    """
    t1_rad, t2_rad = np.deg2rad(t1), np.deg2rad(t2)
    # Handle cases crossing 0 degrees
    if t2 < t1:
        t2_rad += 2 * np.pi

    # Angle range occupied by the arrowhead (controls arrow length)
    arrow_angle = np.deg2rad(18)
    # Lateral width of the arrowhead (larger than line width to make it prominent)
    head_width = t * 2.6

    # Angle at the base of the arrowhead
    t_head = t2_rad - arrow_angle

    # Inner and outer radii of the arc (based on line width t)
    r_in = r - t / 2
    r_out = r + t / 2

    # 1. Generate sample points for the outer arc
    t_arc = np.linspace(t1_rad, t_head, 60)
    outer_pts = [(x + r_out * np.cos(tt), y + r_out * np.sin(tt)) for tt in t_arc]

    # 2. Compute key points of the arrowhead polygon
    # Outer base corner
    head_outer = (x + (r + head_width / 2) * np.cos(t_head),
                  y + (r + head_width / 2) * np.sin(t_head))
    # Tip (strictly on the base radius r)
    tip = (x + r * np.cos(t2_rad), y + r * np.sin(t2_rad))
    # Inner base corner
    head_inner = (x + (r - head_width / 2) * np.cos(t_head),
                  y + (r - head_width / 2) * np.sin(t_head))

    # 3. Generate sample points for the inner arc (reversed for closure)
    inner_pts = [(x + r_in * np.cos(tt), y + r_in * np.sin(tt)) for tt in t_arc[::-1]]

    # Combine all vertices: outer arc -> outer arrow base -> tip -> inner arrow base -> inner arc
    vertices = outer_pts + [head_outer, tip, head_inner] + inner_pts
    return vertices

def draw_higher_order_kuramoto(ax):
    """Draw a schematic diagram of the higher-order Kuramoto system (ultimate advanced version)."""
    ax.set_aspect("equal")
    ax.axis("off")

    # Node center positions (equilateral triangle arrangement)
    pos = np.array([
        [0.50, 0.82],  # Top blue
        [0.15, 0.25],  # Bottom-left orange
        [0.85, 0.25],  # Bottom-right green
    ])
    colors = ["#3A91C9", "#E99A45", "#79B94E"]
    node_radius = 0.10

    # Unified counter-clockwise rotation angle definitions (start angle, end angle)
    theta_specs = [
        (180, 320),  # Blue
        (40, 180),   # Orange
        (300, 80),   # Green
    ]

    # 1. Draw the three-body interaction face (2-simplex)
    triangle = Polygon(
        pos, closed=True,
        facecolor="#8FC5DE", edgecolor="#3A91C9",
        alpha=0.3, linewidth=1.2, linestyle="--", zorder=1
    )
    # Add a very subtle shadow to the triangular face to make it float
    triangle.set_path_effects([pe.withSimplePatchShadow(offset=(1, -1), shadow_rgbFace="#666666", alpha=0.1)])
    ax.add_patch(triangle)

    # 2. Draw pairwise couplings (edges) and ensure they perfectly tangent to the circle edges
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        p1, p2 = pos[i], pos[j]
        v = p2 - p1
        L = np.linalg.norm(v)
        u = v / L

        # Add radius to the start point and subtract from the end point for perfect tangency without crossing
        start = p1 + u * node_radius
        end = p2 - u * node_radius

        ax.plot(
            [start[0], end[0]], [start[1], end[1]],
            color="#4A4A4A", linewidth=2.2,
            solid_capstyle="round", zorder=2
        )

    # 3. Draw perfectly seamless phase-space evolution arrows
    arc_r = 0.16  # Radius of the arrow trajectory
    arc_t = 0.03  # Line width of the arrow body

    for idx, (t1, t2) in enumerate(theta_specs):
        x, y = pos[idx]
        color = colors[idx]

        # Get perfectly joined arrow polygon vertices
        verts = create_arc_arrow_polygon(x, y, arc_r, arc_t, t1, t2)
        arrow_poly = Polygon(
            verts, closed=True,
            facecolor=color, edgecolor="white", linewidth=0.5,
            zorder=4
        )
        ax.add_patch(arrow_poly)

        # Add a small dot at the start point to echo the rotation
        start_x = x + arc_r * np.cos(np.deg2rad(t1))
        start_y = y + arc_r * np.sin(np.deg2rad(t1))
        ax.add_patch(Circle(
            (start_x, start_y), arc_t / 2,
            facecolor=color, edgecolor="white", linewidth=0.5, zorder=4
        ))

    # 4. Draw high-quality nodes (with highlights and shadows for a 3D effect)
    for i, (p, color) in enumerate(zip(pos, colors)):
        # Node outer glow/halo
        ax.add_patch(Circle(
            p, node_radius * 1.15,
            facecolor=color, edgecolor="none", alpha=0.2, zorder=3
        ))
        # Node main solid body
        ax.add_patch(Circle(
            p, node_radius,
            facecolor=color, edgecolor="#333333", linewidth=1.5, zorder=5
        ))
        # Add a very faint highlight arc at the top-left for a glass/UI texture
        ax.add_patch(Circle(
            (p[0] - node_radius * 0.2, p[1] + node_radius * 0.2),
            node_radius * 0.6,
            facecolor="white", edgecolor="none", alpha=0.15, zorder=6
        ))

    # Boundary fine-tuning
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

if __name__ == "__main__":
    # Enlarge the canvas to leave enough space for outer arrows
    fig, ax = plt.subplots(figsize=(3, 3))
    draw_higher_order_kuramoto(ax)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    fig.savefig(os.path.join(OUT_DIR, "kuramoto_schematic.png"),
                dpi=600, bbox_inches="tight", pad_inches=0.02,
                facecolor="white")
    plt.close(fig)
    print(f"Drawing complete, high-resolution image saved to {OUT_DIR}/")