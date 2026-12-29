"""Plotly drawing of the gripper computed from the simulation equations.

Every joint position comes from `wof.kinematics` (the same functions the
simulator uses).  Only cosmetic sizes (plate thickness, pad thickness, motor
housing radius, object height) are drawing conventions.  The links lie in
separate parallel planes, as in a real slider-crank, so overlaps in this 2-D
view are out-of-plane and not collisions.  Pad compression delta = W - G is
drawn split equally between the two pads.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ..config import Design, Environment, Losses
from ..kinematics import jaw_gap, jaw_gap_rate, joint_positions
from .style import INK_2, MECH, plotly_layout

PLATE = 6.0
PAD = 3.0
OBJ_H = 22.0  # drawn object height, mm (out-of-plane size is irrelevant to the model)


def _rect(x0, x1, y0, y1):
    return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]


def _poly(xy, color, line=None, name="", opacity=1.0, hover=None):
    x, y = xy
    return go.Scatter(x=x, y=y, fill="toself", fillcolor=color, mode="lines",
                      line=dict(color=line or color, width=1.2), name=name, opacity=opacity,
                      hoverinfo="text" if hover else "skip", text=hover, showlegend=False)


def _line(x, y, color, width, name="", dash=None, hover=None):
    return go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width, dash=dash), name=name,
                      hoverinfo="text" if hover else "skip", text=hover, showlegend=False)


def mechanism_traces(d: Design, env: Environment, theta: float, losses: Losses | None = None,
                     N: float | None = None) -> list[go.Scatter]:
    """Traces for one motor angle (radians).  N: grip force to annotate (optional)."""
    r, L, h, b, W = d.r, d.L, d.h, d.b, env.W
    jp = joint_positions(theta, r, L, h, b)
    (ox, oy), (px, py), (sx, sy) = jp["O"], jp["P"], jp["S"]
    G = float(jaw_gap(theta, r, L, h, b))
    delta = max(0.0, W - G)
    e = (losses or Losses()).jaw_height
    yc = h + e  # object centre height = pad contact height above the guide axis
    ylo, yhi = yc - OBJ_H / 2, yc + OBJ_H / 2
    tr: list[go.Scatter] = []

    # guide rail and travel envelope of the crank pin
    tr.append(_line([-PLATE - PAD - 6, b + r + 8], [h, h], "#c4c4c4", 1.0, dash="dot"))
    arc = np.linspace(env.theta0, env.theta_max, 60)
    tr.append(_line(b + r * np.cos(arc), r * np.sin(arc), "#b3c6e0", 1.2, dash="dot",
                    hover=f"crank-pin travel {env.theta0_deg:.0f}° to {env.theta_max_deg:.0f}°"))

    # fixed jaw (frame) and its pad
    tr.append(_poly(_rect(-PAD - PLATE, -PAD, h - 9, yhi + 6), "#e6e3dc", MECH["frame"], hover="fixed jaw"))
    fixed_pad_face = -delta / 2
    tr.append(_poly(_rect(-PAD, fixed_pad_face, ylo + 2, yhi - 2), MECH["pad"], hover="pad (fixed jaw)"))

    # object (rigid block of width W)
    ob = _rect(fixed_pad_face, fixed_pad_face + W, ylo, yhi)
    tr.append(_poly(ob, MECH["object"], MECH["object_edge"], hover=f"object, width {W:.1f} mm"))

    # carriage on the guide, movable jaw plate and pad
    cl = (losses or Losses()).carriage_length
    tr.append(_poly(_rect(sx - cl / 2, sx + cl / 2, h - 4, h + 3), "#4a4a4a", MECH["carriage"],
                    hover=f"carriage, gap G = {G:.2f} mm"))
    moving_pad_face = sx + delta / 2 if delta > 0 else sx
    tr.append(_poly(_rect(sx + PAD, sx + PAD + PLATE, h, yhi + 6), "#e6e3dc", MECH["frame"], hover="movable jaw"))
    tr.append(_poly(_rect(min(moving_pad_face, sx + PAD), sx + PAD, ylo + 2, yhi - 2), MECH["pad"],
                    hover=f"pad compression δ = {delta:.2f} mm"))

    # motor housing, crank, rod, joints
    tr.append(_poly((ox + 7.5 * np.cos(np.linspace(0, 2 * np.pi, 40)), oy + 7.5 * np.sin(np.linspace(0, 2 * np.pi, 40))),
                    "#efefef", "#8a8a8a", hover="motor"))
    tr.append(_line([sx, px], [sy, py], MECH["rod"], 5.0, hover=f"connecting rod L = {L:.1f} mm"))
    tr.append(_line([ox, px], [oy, py], MECH["crank"], 6.5, hover=f"crank r = {r:.1f} mm, θ = {np.rad2deg(theta):.1f}°"))
    tr.append(go.Scatter(x=[ox, px, sx], y=[oy, py, sy], mode="markers",
                         marker=dict(size=[11, 9, 9], color=MECH["joint"], line=dict(color=INK_2, width=2)),
                         hoverinfo="text", text=["motor axis O", "crank pin P", "carriage pin S"], showlegend=False))

    if N is not None and N > 0 and delta > 0:
        L_arrow = 4 + 0.6 * N
        tr.append(go.Scatter(x=[moving_pad_face + L_arrow, moving_pad_face], y=[yc, yc], mode="lines+markers",
                             line=dict(color=MECH["force"], width=3),
                             marker=dict(symbol="arrow", size=12, angleref="previous", color=MECH["force"]),
                             hoverinfo="text", text=f"grip force N = {N:.1f} N", showlegend=False))
    return tr


def mechanism_figure(d: Design, env: Environment, theta: float, losses: Losses | None = None,
                     N: float | None = None, height: int = 320, annotate: bool = True) -> go.Figure:
    fig = go.Figure(mechanism_traces(d, env, theta, losses, N))
    r, h, b = d.r, d.h, d.b
    x0, x1 = -PAD - PLATE - 8, b + r + 12
    y0, y1 = min(-r - 8, h - 14), max(r + 8, h + 12 + OBJ_H / 2 + 12)
    lay = plotly_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="closest")
    lay["xaxis"] = dict(range=[x0, x1], visible=False, scaleanchor="y", scaleratio=1, fixedrange=True)
    lay["yaxis"] = dict(range=[y0, y1], visible=False, fixedrange=True)
    fig.update_layout(**lay)
    if annotate:
        G = float(jaw_gap(theta, d.r, d.L, d.h, d.b))
        J = float(jaw_gap_rate(theta, d.r, d.L, d.h))
        fig.add_annotation(x=x0 + 1, y=y0 + 2, xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"θ = {np.rad2deg(theta):.1f}°   G = {G:.2f} mm   |dG/dθ| = {abs(J):.2f} mm/rad",
                           font=dict(size=12, color=INK_2))
        fig.add_annotation(x=b, y=-9.5, text="O", showarrow=False, font=dict(size=11, color=INK_2))
    return fig


def animation_figure(d: Design, env: Environment, losses: Losses | None = None, n_frames: int = 48,
                     theta_stop: float | None = None, height: int = 360) -> go.Figure:
    """Closing motion from theta0 to theta_stop (where the reference simulation stops)."""
    stop = env.theta_max if theta_stop is None or not np.isfinite(theta_stop) else theta_stop
    thetas = np.linspace(env.theta0, stop, n_frames)
    fig = mechanism_figure(d, env, thetas[0], losses, height=height, annotate=False)
    fig.frames = [go.Frame(data=mechanism_traces(d, env, t, losses), name=f"{np.rad2deg(t):.1f}") for t in thetas]
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=1.0, xanchor="left", yanchor="top",
                          pad=dict(l=6, t=6), bgcolor="#ffffff", bordercolor="#cfcfcf",
                          buttons=[dict(label="▶ Play closing", method="animate",
                                        args=[None, dict(frame=dict(duration=60, redraw=True), fromcurrent=False,
                                                         transition=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.18, len=0.8, y=1.02, yanchor="bottom", currentvalue=dict(prefix="θ = ", suffix="°"),
                      pad=dict(t=0, b=0), font=dict(size=10, color=INK_2),
                      steps=[dict(method="animate", label=f.name,
                                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for f in fig.frames])],
    )
    return fig
