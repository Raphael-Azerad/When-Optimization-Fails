"""Page 1: Mechanism Explorer -- the linkage, its closing motion and its limits."""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from wof.config import Design, DesignArrays, Environment, Losses
from wof.reference import closing_curve
from wof.viz import app_common as ac
from wof.viz.mechanism import animation_figure, mechanism_figure
from wof.viz.style import INK_2, METHOD_COLORS, plotly_layout

ac.page_setup("Mechanism Explorer")

BUILTIN = {
    "Brief example A: b = 117.3 mm (attractive on paper)": dict(r=20.0, L=60.0, h=0.0, b=117.3),
    "Brief example B: b = 115.0 mm (more compression)": dict(r=20.0, L=60.0, h=0.0, b=115.0),
}
DEFAULT_ENV = dict(W=40.0, torque=0.20, mu=0.35, k=12.0)


def load_presets() -> dict:
    out = {}
    p = ac.presets_path()
    if p.exists():
        for name, v in json.loads(p.read_text()).items():
            out[name] = {k: v[k] for k in ("r", "L", "h", "b")}
    out.update(BUILTIN)
    return out


PRESETS = load_presets()


def apply(values: dict) -> None:
    for k, v in values.items():
        st.session_state[k] = float(v)


def on_preset() -> None:
    name = st.session_state["preset"]
    if name in PRESETS:
        apply({**PRESETS[name], **DEFAULT_ENV})
        st.session_state["theta"] = 155.0


if "r" not in st.session_state:
    first = next(iter(PRESETS))
    st.session_state["preset"] = st.session_state.get("pending_preset", first)
    apply({**PRESETS.get(st.session_state["preset"], PRESETS[first]), **DEFAULT_ENV})
    st.session_state["theta"] = 155.0
if "pending_design" in st.session_state:  # sent from another page
    apply({**st.session_state.pop("pending_design"), **DEFAULT_ENV})
    st.session_state["preset"] = "Custom"
    st.session_state["theta"] = 155.0

ac.header("Page 1 · Mechanism", "Mechanism Explorer",
          "An offset slider-crank gripper drawn from the same equations the simulator uses. Rotate the motor, "
          "change the geometry, and compare what the ideal analysis promises with what the closing simulation "
          "delivers.")

# ------------------------------------------------------------------ controls
with st.sidebar:
    st.markdown("### Preset")
    st.selectbox("Mechanism", list(PRESETS) + ["Custom"], key="preset", on_change=on_preset,
                 label_visibility="collapsed")
    if st.button("Reset to preset", width="stretch"):
        on_preset()
        st.rerun()
    st.markdown("### Geometry (mm)")
    st.slider("Crank length r", 14.0, 30.0, step=0.1, key="r")
    st.slider("Rod length L", 50.0, 85.0, step=0.1, key="L")
    st.slider("Slider offset h", -10.0, 10.0, step=0.1, key="h")
    st.slider("Motor position b", 85.0, 155.0, step=0.1, key="b")
    st.markdown("### Operating conditions")
    st.slider("Object width W (mm)", 30.0, 50.0, step=0.1, key="W")
    st.slider("Motor torque τ (N·m)", 0.05, 0.50, step=0.01, key="torque")
    st.slider("Pad stiffness k (N/mm)", 2.0, 150.0, step=0.5, key="k")
    st.slider("Object friction μ", 0.0, 0.8, step=0.01, key="mu")
    st.markdown('<div class="wof-note">All values are hypothetical computational assumptions, not measurements '
                'of a manufactured gripper.</div>', unsafe_allow_html=True)

ss = st.session_state
d = Design(ss.r, ss.L, ss.h, ss.b)
env = Environment(W=ss.W, torque_Nm=ss.torque, mu=ss.mu, k=ss.k)
res = ac.evaluate_design(d, env)
admissible = res["geo_status"] < 0
kg = lambda N: float(ac.to_kg(N, env))  # noqa: E731

# ------------------------------------------------------------------ top: drawing + numbers
left, right = st.columns([1.55, 1.0], gap="large")
with left:
    theta = np.deg2rad(st.slider("Motor angle θ (degrees)", env.theta0_deg, env.theta_max_deg, key="theta", step=0.25))
    mode = st.radio("View", ["Inspect angle", "Animate closing"], horizontal=True, label_visibility="collapsed")
    N_here = None
    if admissible:
        G_here = float(np.interp(theta, *[closing_curve(DesignArrays.single(d, env), 0, n=600)[k] for k in ("theta", "G")]))
        stop = res["theta_end_C"]
        if theta <= stop:
            N_here = ss.k * max(0.0, env.W - G_here)
        else:
            N_here = res["N_C"]
    if mode == "Animate closing":
        stop = res["theta_end_C"] if admissible else env.theta_max
        st.plotly_chart(animation_figure(d, env, Losses(), theta_stop=stop), width="stretch",
                        config={"displayModeBar": False})
        st.markdown('<div class="wof-note">The animation stops where the reference simulation stops '
                    '(stall, force cap or end of travel).</div>', unsafe_allow_html=True)
    else:
        if admissible and theta > res["theta_end_C"]:
            st.markdown(f'<div class="wof-note">The motor cannot reach {np.rad2deg(theta):.1f}°: closing stops at '
                        f'{np.rad2deg(res["theta_end_C"]):.1f}° ({ac.status_name(res["status_C"])}). '
                        'The drawing shows the unloaded kinematics; the force arrow shows the force where '
                        'the motion stopped.</div>', unsafe_allow_html=True)
        st.plotly_chart(mechanism_figure(d, env, theta, Losses(), N=N_here), width="stretch",
                        config={"displayModeBar": False})

with right:
    if not admissible:
        name = ac.status_name(res["geo_status"])
        ac.box("flag", f"<b>Not a working gripper: {name}.</b><br>{ac.LIMIT_EXPLANATION[name]}")
        st.markdown(ac.stat("Opening at θ₀", f"{res['G_open']:.1f} mm", f"object {env.W:.1f} mm + 2 mm clearance")
                    + ac.stat("Gap at θ_max", f"{res['G_end']:.1f} mm"), unsafe_allow_html=True)
    else:
        lim = ac.status_name(res["status_C"])
        c1, c2 = st.columns(2)
        c1.markdown(
            ac.stat("Contact angle", f"{np.rad2deg(res['theta_c']):.1f}°",
                    f"{np.rad2deg(res['travel_after_contact']):.1f}° of travel left")
            + ac.stat("Available compression", f"{res['delta_avail']:.2f} mm", "W − G(θ_max)")
            + ac.stat("|dG/dθ| at contact", f"{abs(res['J_c']):.2f} mm/rad",
                      f"ideal force gain {1000 / abs(res['J_c']):.0f} N per N·m"),
            unsafe_allow_html=True)
        c2.markdown(
            ac.stat("A · ideal prediction", f"{kg(res['N_A']):.3f} kg", f"{res['N_A']:.1f} N at contact")
            + ac.stat("B · corrected", f"{kg(res['N_B']):.3f} kg", f"{res['N_B']:.1f} N")
            + ac.stat("B* · frictionless closing", f"{kg(res['N_Bstar']):.3f} kg", f"{res['N_Bstar']:.1f} N")
            + ac.stat("C · reference simulation", f"{kg(res['N_C']):.3f} kg",
                      f"{res['N_C']:.1f} N · {lim}"),
            unsafe_allow_html=True)
        ratio = res["N_A"] / max(res["N_C"], 1e-9)
        kind = "flag" if ratio > 1.5 else ("warn" if ratio > 1.15 else "ok")
        ac.box(kind, f"<b>Limiting condition: {lim}.</b> {ac.LIMIT_EXPLANATION[lim]}"
               + (f"<br>The ideal model overestimates this design by a factor of {ratio:.1f}." if ratio > 1.15 else ""))
        if res["nonmonotone"]:
            st.markdown('<div class="wof-note">Required torque is non-monotone along this closing path; the '
                        'simulator stops at the first stall, not at a later reachable root.</div>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ linked curves
if admissible:
    st.markdown("## Along the closing motion")
    cur = closing_curve(DesignArrays.single(d, env), 0, Losses(), n=500)
    th = np.rad2deg(cur["theta"])
    thc, the = np.rad2deg(res["theta_c"]), np.rad2deg(res["theta_end_C"])
    zoom = [max(env.theta0_deg, thc - 15.0), env.theta_max_deg + 0.5]
    reach = cur["theta"] <= res["theta_end_C"] + 1e-12
    after = cur["theta"] >= res["theta_c"]
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.065,
                        subplot_titles=("Jaw gap G (mm)", "Grip force (N)", "|dG/dθ| (mm/rad)", "Motor torque (N·m)"))
    fig.add_trace(go.Scatter(x=th, y=cur["G"], line=dict(color=INK_2, width=2), name="G(θ)", showlegend=False,
                             hovertemplate="θ %{x:.1f}°<br>G %{y:.2f} mm<extra></extra>"), 1, 1)
    fig.add_hline(y=env.W, line=dict(color="#b0b0b0", dash="dot", width=1), row=1, col=1)
    fig.add_annotation(x=th[0], y=env.W, text="object width", showarrow=False, yshift=9, xanchor="left",
                       font=dict(size=10, color=INK_2), row=1, col=1)
    ideal_local = np.minimum(env.tau / np.abs(cur["J"]), env.N_cap)
    fig.add_trace(go.Scatter(x=th[after], y=ideal_local[after], line=dict(color=METHOD_COLORS["A (ideal)"], width=2, dash="dash"),
                             name="τ/|dG/dθ| (ideal, if force were available)",
                             hovertemplate="θ %{x:.1f}°<br>τ/|J| %{y:.1f} N<extra></extra>"), 1, 2)
    m = reach & after
    fig.add_trace(go.Scatter(x=th[m], y=cur["N_pad"][m], line=dict(color="#257de0", width=2.4),
                             name="pad force k·δ along reachable path",
                             hovertemplate="θ %{x:.1f}°<br>k·δ %{y:.1f} N<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=[thc], y=[res["N_A"]], mode="markers", marker=dict(size=10, color=METHOD_COLORS["A (ideal)"],
                             line=dict(color="white", width=2)), name="Model A prediction",
                             hovertemplate="A: %{y:.1f} N at contact<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=[the], y=[res["N_C"]], mode="markers", marker=dict(size=10, color="#257de0",
                             line=dict(color="white", width=2)), name="reference stop",
                             hovertemplate="C: %{y:.1f} N at stop<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=th, y=np.abs(cur["J"]), line=dict(color=INK_2, width=2), name="|dG/dθ|", showlegend=False,
                             hovertemplate="θ %{x:.1f}°<br>|J| %{y:.2f} mm/rad<extra></extra>"), 1, 3)
    fig.add_trace(go.Scatter(x=th[after], y=cur["tau_req_ideal"][after] / 1000, line=dict(color=METHOD_COLORS["B* (quasi-static, frictionless)"], width=2, dash="dash"),
                             name="required, frictionless (B*)",
                             hovertemplate="θ %{x:.1f}°<br>%{y:.3f} N·m<extra></extra>"), 1, 4)
    fig.add_trace(go.Scatter(x=th[after], y=cur["tau_req"][after] / 1000, line=dict(color="#257de0", width=2.4),
                             name="required, with friction (C)",
                             hovertemplate="θ %{x:.1f}°<br>%{y:.3f} N·m<extra></extra>"), 1, 4)
    fig.add_hline(y=env.torque_Nm, line=dict(color="#b0b0b0", dash="dot", width=1), row=1, col=4)
    fig.add_annotation(x=zoom[0], y=env.torque_Nm, text="motor torque", showarrow=False, yshift=9, xanchor="left",
                       font=dict(size=10, color=INK_2), row=1, col=4)
    for c in range(1, 5):
        fig.add_vline(x=np.rad2deg(theta), line=dict(color="#c9c9c9", width=1), row=1, col=c)
        fig.add_vrect(x0=thc, x1=the, fillcolor="#1b64be", opacity=0.05, line_width=0, row=1, col=c)
    fig.update_xaxes(range=zoom, row=1, col=2)
    fig.update_xaxes(range=zoom, row=1, col=4)
    fig.update_yaxes(range=[0, max(env.N_cap * 1.15, 1)], row=1, col=2)
    fig.update_yaxes(range=[0, env.torque_Nm * 1.6], row=1, col=4)
    lay = plotly_layout(height=330, hovermode="x unified",
                        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=11, color=INK_2)),
                        margin=dict(l=40, r=10, t=40, b=40))
    lay.pop("xaxis")
    lay.pop("yaxis")
    fig.update_layout(**lay)
    fig.update_xaxes(gridcolor="#eee", ticksuffix="°", linecolor="#bdbdbd")
    fig.update_yaxes(gridcolor="#eee", linecolor="#bdbdbd")
    fig.update_annotations(font_size=12)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="wof-note">Force and torque panels zoom to the last 15° before contact onward. Shaded: from first contact to where the reference simulation stops. '
                'Model A evaluates the dashed orange curve at the contact angle, where the pads are not yet '
                'compressed. The motion can only build force along the blue curve, which stops when the required '
                'torque meets the motor torque or the travel ends.</div>', unsafe_allow_html=True)

with st.expander("Equations used on this page"):
    st.latex(r"G(\theta)=b+r\cos\theta-\sqrt{L^2-(h-r\sin\theta)^2},\qquad J(\theta)=\frac{dG}{d\theta}=-\frac{r\sin(\theta-\varphi)}{\cos\varphi}")
    st.latex(r"N_A=\min\!\left(\frac{\tau}{|J(\theta_c)|},N_{cap}\right),\quad N_B=\min\!\left(\frac{\tau}{|J(\theta_c)|},\,k\,\delta_{avail},\,N_{cap}\right),\quad m=\frac{2\mu N}{g+a}")
    st.latex(r"\text{Reference: first }\theta\ge\theta_c\text{ with } \tau_{req}(\theta)=\tau,\ k\delta(\theta)=N_{cap}\text{ or }\theta=\theta_{max};\ \ \tau_{req}=N|J|\text{ (B*) or with guide and pin friction (C)}")
