import pandas as pd
import streamlit as st
from game_rules import LEVELS
from system_model import DEFAULTS


def render():
    st.title("Theory and methods")
    st.caption("The physics, assumptions, numerical method and verification behind both models.")

    tabs = st.tabs(["Overview", "Pad Cooling Lab model", "Full system model",
                    "Second law", "Numerical method", "Verification", "Assumptions and limits",
                    "Launch game and 3D views"])

    # ------------------------------------------------------------------ overview
    with tabs[0]:
        st.markdown(r"""
### The engineering problem
Flight avionics on a rocket dissipate hundreds of watts. On the pad, a ground cooling
loop pumps chilled coolant through a cold plate bolted to the avionics chassis. A few
minutes before liftoff the umbilical disconnects and active cooling stops. From then on,
the electronics only have their own thermal mass (plus any phase change material) to
absorb heat through the gap and ascent, while aerodynamic heating warms the compartment.

The design question: **how cold and how heavy must the system be at umbilical cutoff so
that the electronics stay under their allowable temperature until the end of ascent?**

### Two models in this app
| Page | Model | Purpose |
|---|---|---|
| Pad Cooling Lab | One lumped node, closed-form checks | Builds intuition, analytic validation |
| Full system model | Five storage nodes plus three steady-flow devices | Shows every component working together |

### Mission timeline
| Phase | Time window | Cooling | Avionics power | Environment |
|---|---|---|---|---|
| Pad | $0 \le t < t_{pad}$ | Coolant flowing | $P_{pad}$ | Ambient air |
| Gap | $t_{pad} \le t < t_{lift}$ | Off | $P_{pad}$ | Ambient air |
| Ascent | $t_{lift} \le t \le t_{end}$ | Off | $P_{flight}$ | Aero heating on wall |
""")

    # ------------------------------------------------------------------ pad lab
    with tabs[1]:
        st.markdown(r"""
### Control mass: the avionics box
The whole box is one lumped node with heat capacity $C = m c$. The first law for a
closed system with no work and no kinetic or potential energy change:
$$
C\,\frac{dT}{dt} = P - \dot Q_{out}
$$

### Cold plate as a steady flow device
Coolant passes through the plate. The plate wall is at the box temperature $T$
(uniform), so the coolant sees a constant-temperature wall. Over a slice of the passage:
$$
\dot m c_p\,dT_f = U\,dA\,(T - T_f)
\;\Rightarrow\;
\frac{T - T_{out}}{T - T_{in}} = e^{-UA/(\dot m c_p)}
$$
This gives the effectiveness and the heat removed:
$$
\varepsilon = 1 - e^{-NTU},\qquad NTU = \frac{UA}{\dot m c_p},\qquad
\dot Q = \varepsilon\,\dot m c_p\,(T - T_{in}) = G\,(T - T_{in})
$$
$G = \varepsilon \dot m c_p$ is an effective conductance. The SSSF energy balance
$\dot Q = \dot m c_p (T_{out} - T_{in})$ then gives the outlet temperature.

### Analytic pad solution
With cooling on, the box equation is linear:
$$
C\frac{dT}{dt} = P - G(T - T_{in})
\;\Rightarrow\;
T(t) = T_{ss} + (T_0 - T_{ss})\,e^{-Gt/C},\qquad T_{ss} = T_{in} + \frac{P}{G}
$$
The lab compares the numerical solution against this formula (validation expander).

### After cutoff
Cooling stops and only a small leak $UA_{leak}(T - T_{wall})$ remains, so the box heats
almost adiabatically at roughly $P/C$ kelvin per second.

### Minimum flow rate
The box has a temperature budget. To finish ascent at $T_{lim}$ with adiabatic heating,
it must leave the pad no hotter than
$$
T_{target} = T_{lim} - \frac{P\,(t_{gap} + t_{ascent})}{C}
$$
Steady pad operation at $T_{target}$ needs $G_{req} = P/(T_{target} - T_{in})$, solved for
$\dot m$ with a bracketing root finder (Brent's method). As $\dot m \to \infty$,
$G \to UA$, so if $G_{req} \ge UA$ **no flow rate is enough**: the cold plate itself is the
bottleneck (the convective limit shown in the app).
""")

    # ------------------------------------------------------------------ system
    with tabs[2]:
        st.markdown(r"""
### Components
**Storage nodes** (control masses, each with a first-law ODE): electronics $T_e$,
chassis and cold plate $T_c$, PCM pack (enthalpy $H$), compartment wall $T_w$,
ground reservoir $T_r$.

**Flow devices** (control volumes treated as steady state, steady flow at each instant,
because the coolant inside them has negligible storage compared with the masses above):
pump, chiller evaporator, cold plate passage.

Coolant path on the pad: reservoir $\to$ pump $(T_1)$ $\to$ chiller $(T_2$, supply$)$
$\to$ cold plate $(T_3$, return$)$ $\to$ reservoir.

### Node energy balances
$$
C_e\frac{dT_e}{dt} = P(t) - UA_{ec}(T_e - T_c)
$$
$$
C_c\frac{dT_c}{dt} = UA_{ec}(T_e - T_c) - \dot Q_{cp} - UA_{pcm}(T_c - T_p) - UA_{cw}(T_c - T_w)
$$
$$
\frac{dH}{dt} = UA_{pcm}(T_c - T_p)
$$
$$
C_w\frac{dT_w}{dt} = UA_{cw}(T_c - T_w) + UA_{wa}(T_{amb} - T_w)\big|_{pad,\,gap} + \dot Q_{aero}(t)\big|_{ascent}
$$
$$
M_r c_p\frac{dT_r}{dt} = \dot m c_p (T_3 - T_r) + UA_r (T_{amb} - T_r)
$$
The external convection term on the wall is switched off in ascent (thin air, and the
aero heating term represents the external environment instead).

### SSSF devices
For each device with liquid coolant (incompressible, negligible kinetic and potential
energy changes):
$$
0 = \dot Q - \dot W + \dot m\,(h_{in} - h_{out}),\qquad h_{out} - h_{in} \approx c_p (T_{out} - T_{in})
$$

**Pump.** Loop pressure drop is turbulent, $\Delta P = k\dot V^2$, and shaft power is
$$
\dot W_{pump} = \frac{\dot V\,\Delta P}{\eta},\qquad \dot V = \dot m/\rho
$$
Around a closed loop the pressure rise is all lost to friction, so every watt of shaft
work ends up as internal energy in the coolant. The model adds it at the pump outlet:
$T_1 = T_r + \dot W_{pump}/(\dot m c_p)$.

**Chiller evaporator.** Refrigerant boils at $T_{evap}$, a uniform-temperature wall, so
the same $\varepsilon$-NTU relation applies, capped by the chiller capacity:
$$
\dot Q_{ch} = \min\!\left(\dot Q_{max},\; \varepsilon_{ch}\dot m c_p (T_1 - T_{evap})\right),\qquad
T_2 = T_1 - \frac{\dot Q_{ch}}{\dot m c_p}
$$

**Cold plate.** $\dot Q_{cp} = \varepsilon_{cp}\,\dot m c_p\,(T_c - T_2)$ and
$T_3 = T_2 + \dot Q_{cp}/(\dot m c_p)$.

### Chiller work (refrigeration cycle)
The chiller is a refrigerator rejecting heat to a condenser assumed 10 K above ambient.
$$
COP_{Carnot} = \frac{T_L}{T_H - T_L},\qquad COP = f\,COP_{Carnot},\qquad \dot W_{ch} = \frac{\dot Q_{ch}}{COP}
$$
with $T_L = T_{evap}$ and $T_H = T_{amb} + 10\,\text{K}$ in kelvin. A colder evaporator
gives a colder supply but a lower COP and more electricity, a direct second-law trade.

### Phase change material (enthalpy method)
Tracking enthalpy avoids a discontinuity at melting. With $h = H/m$ referenced to solid
at 0 C:
$$
T_p(h) =
\begin{cases}
h/c & h < c\,T_m \\
T_m & c\,T_m \le h \le c\,T_m + L \\
T_m + (h - cT_m - L)/c & h > c\,T_m + L
\end{cases}
\qquad
\text{melt fraction} = \frac{h - cT_m}{L}
$$
While melting, the PCM absorbs heat at constant temperature, acting as a large
heat capacity exactly when the electronics need it.

### Aero heating
An idealized pulse stands in for trajectory-based heating:
$$
\dot Q_{aero}(t) = \dot Q_{peak}\,\sin^2(\pi\tau),\qquad \tau = \frac{t - t_{lift}}{f\,t_{ascent}},\quad 0 \le \tau \le 1
$$
""")
        st.markdown("### Default parameter values")
        rows = [
            ("P_pad, P_flight", f"{DEFAULTS['P_pad']:.0f}, {DEFAULTS['P_flight']:.0f} W", "Representative high-power avionics"),
            ("C_e, C_c", f"{DEFAULTS['C_e']/1e3:.0f}, {DEFAULTS['C_c']/1e3:.0f} kJ/K", "About 4 kg boards, 13 kg aluminum chassis (c about 900 J/kg-K)"),
            ("UA_ec, UA_cp", f"{DEFAULTS['UA_ec']:.0f}, {DEFAULTS['UA_cp']:.0f} W/K", "Assumed contact and convection conductances"),
            ("Coolant", f"water, cp {DEFAULTS['cp']:.0f} J/kg-K, rho {DEFAULTS['rho']:.0f} kg/m^3", "Property table near 20 C"),
            ("PCM", f"{DEFAULTS['m_pcm']} kg, L {DEFAULTS['L_pcm']/1e3:.0f} kJ/kg, Tm {DEFAULTS['T_melt']:.0f} C", "Paraffin-like wax, typical latent heat range"),
            ("Chiller", f"T_evap {DEFAULTS['T_evap']:.0f} C, max {DEFAULTS['Q_ch_max']:.0f} W, {DEFAULTS['f_carnot']} of Carnot", "Assumed ground unit"),
            ("Aero heating", f"peak {DEFAULTS['Q_aero']:.0f} W over {DEFAULTS['aero_frac']:.0%} of ascent", "Idealized placeholder"),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Parameter", "Default", "Basis"]),
                     hide_index=True, width="stretch")
        st.caption("Defaults are representative assumptions for a teaching model, not data from a "
                   "specific vehicle. Cite your property tables (for example the AME 310 textbook) "
                   "for water and aluminum.")

    # ------------------------------------------------------------------ second law
    with tabs[3]:
        st.markdown(r"""
### Entropy generation
Heat flowing across a finite temperature difference is irreversible. For a conductance
link carrying $\dot Q$ from a hot node to a cold node:
$$
\dot S_{gen} = \dot Q\left(\frac{1}{T_{cold}} - \frac{1}{T_{hot}}\right) \ge 0
$$
For the cold plate passage (a steady flow device receiving $\dot Q_{cp}$ from a wall at $T_c$):
$$
\dot S_{gen,cp} = \dot m c_p \ln\frac{T_3}{T_2} - \frac{\dot Q_{cp}}{T_c} \ge 0
$$
The full system page integrates the sum of these terms (electronics to chassis,
chassis to PCM, chassis to wall, cold plate) over the mission and reports the total
in J/K. Temperatures are in kelvin. Every term is non-negative, which is a useful
consistency check: a negative value would signal a sign error in the model.

### Design meaning
Large temperature differences make heat flow fast but generate more entropy. Driving
the evaporator colder increases $T_c - T_2$, removes heat faster, and raises entropy
generation and chiller work at the same time. The chiller COP display shows the cost.
""")

    # ------------------------------------------------------------------ numerics
    with tabs[4]:
        st.markdown(r"""
### Full system: fourth-order Runge-Kutta
The state vector is
$y = [T_e,\,T_c,\,T_r,\,T_w,\,H,\,E_{net},\,E_{chill},\,S_{gen}]$ and
$\dot y = f(t, y)$. Each step of size $h$:
$$
k_1 = f(t, y),\quad k_2 = f(t+\tfrac h2, y+\tfrac h2 k_1),\quad
k_3 = f(t+\tfrac h2, y+\tfrac h2 k_2),\quad k_4 = f(t+h, y+h k_3)
$$
$$
y_{n+1} = y_n + \frac h6 (k_1 + 2k_2 + 2k_3 + k_4)
$$
* Each mission phase is integrated separately, so no step straddles the cutoff or
  liftoff switch (the right-hand side is discontinuous there).
* Default step $h = 1$ s. The fastest time constant is about
  $C_e / UA_{ec} = 100$ s, so the step is far inside the stability limit of RK4.
* The extra states $E_{net}$, $E_{chill}$ and $S_{gen}$ integrate energy crossing the
  boundary, chiller electricity and entropy generation alongside the temperatures.

### Pad Cooling Lab: adaptive solver
The single-node lab uses SciPy `solve_ivp` (explicit Runge-Kutta 4(5), adaptive step)
with tight tolerances, again split at the cutoff time. The required flow rate is found
with `brentq`, a bracketing root finder that cannot diverge once a sign change is found.
""")

    # ------------------------------------------------------------------ verification
    with tabs[5]:
        st.markdown(r"""
### How we know the code is right
| Check | What it tests | Where |
|---|---|---|
| Analytic comparison | Numerical pad solution against $T_{ss} + (T_0 - T_{ss})e^{-Gt/C}$ | Lab validation expander, `test_model.py` |
| First-law closure | $\Delta U_{stored} = \int(\text{energy in} - \text{energy out})\,dt$ at every time | Energy balance metric on both pages |
| Step independence | Peak temperature changes negligibly when the step is halved | `test_model.py`, `test_system.py` |
| Root finder | Required flow actually produces the target steady temperature | `test_model.py` |
| Second law | Integrated entropy generation is non-negative | `test_system.py` |
| Limiting cases | Removing PCM raises the peak; chiller never exceeds its capacity | `test_system.py` |

**Reading the energy balance number honestly.** First-law closure confirms that the
equations are internally consistent (every heat flow leaving one node enters another or
crosses the boundary). It does not prove the model matches a real vehicle. That would
need test data or a higher-fidelity reference.

Stored energy used in the check:
$$
U = C_e T_e + C_c T_c + M_r c_p T_r + C_w T_w + H
$$
""")

    # ------------------------------------------------------------------ limits
    with tabs[6]:
        st.markdown(r"""
### Main assumptions
* **Lumped nodes.** Each body has one uniform temperature. Valid when internal
  conduction is fast compared with surface heat transfer (small Biot number). Real
  boards have hot spots, so the electronics node represents an average, and
  component junction temperatures would be higher.
* **Constant properties** for water, aluminum and PCM over the temperature range.
* **Liquid coolant**, incompressible, no kinetic or potential energy changes, no phase change in the loop.
* **SSSF flow devices.** Coolant residence time in the pump, chiller and plate is short
  compared with node time constants.
* **Constant conductances** ($UA$ values do not vary with temperature or flow, except
  through $\varepsilon$).
* **Umbilical disconnect is instantaneous.** Coolant trapped in the plate after cutoff is ignored.
* **Idealized environment.** Aero heating is a prescribed pulse; no radiation to the
  fairing or to space; no altitude-dependent convection.
* **PCM** melts at a single temperature with no subcooling or hysteresis.
* **Chiller** performance is a fixed fraction of Carnot with a fixed condenser approach.

### Ways to extend the model
* Replace the aero pulse with heating computed from a trajectory (velocity and density versus time).
* Split the electronics into several boards to capture hot spots.
* Add temperature-dependent coolant properties or a glycol mixture.
* Fit $UA$ values to measured cold plate data.
""")

    # ------------------------------------------------------------------ game
    with tabs[7]:
        st.markdown(r"""
### What the launch game adds
The Launch Day page runs the **same full system model** (no new physics). The player
chooses the ground-side variables (chiller setpoint $T_{evap}$, pre-chill duration
$t_{pad}$, coolant flow $\dot m$, chiller capacity, PCM mass and melt temperature, cold
plate $UA$). Each mission fixes the environment and the avionics load. The Python model
decides pass or fail; the 3D scene only plays the result back, so the model stays
separate from the interface.

### Pass and fail criteria
The first criterion broken, in time, ends the run.

| Outcome | Test on the simulated history | Physical reason |
|---|---|---|
| Overheat (too little cooling) | $T_e(t) > T_{lim}$ at any time | Electronics exceed their allowable temperature (reliability, brownout) |
| Condensation (too much pre-chill) | $T_c(t) < T_{dew}$ while the vehicle is on the ground | A surface below the air's dew point collects liquid water on the avionics |
| Coolant freeze (too much pre-chill) | $T_2(t) < 0\,^\circ$C while coolant flows | Water freezes in the cold plate channels and blocks flow |
| Cold soak (too much pre-chill) | $T_e(t) < T_{min}$ at any time | Electronics below their qualified operating range |

Pre-chilling is a balance. A colder pad state stores more "cold" for the unpowered
gap and ascent:
$$
\Delta t_{extra} \approx \frac{C_{eff}\,\Delta T_{prechill}}{P}
\qquad\text{and with PCM}\qquad C_{eff}\,\Delta T \to C\,\Delta T + m_{pcm} L
$$
but the same cold surfaces then risk the dew point, freezing and the lower limit.
Freezing the PCM solid on the pad is what makes its latent heat available in flight.

### Score
Only successful flights score (0 to 100):
$$
\text{score} = 25\,\frac{\min(\Delta T_{hot},5)}{5} + 25\,\frac{\min(\Delta T_{cold},5)}{5}
+ 30\left(1 - \frac{m_{pcm}}{5\text{ kg}}\right) + 20\left(1 - \frac{E_{chill}}{1\text{ kWh}}\right)
$$
$\Delta T_{hot} = T_{lim} - \max T_e$ and $\Delta T_{cold}$ is the smallest of
$\min T_c - T_{dew}$, $\min T_e - T_{min}$ and $\min T_2 - 0$. Margins are capped at
5 K so the score rewards a safe design, not an over-designed one; mass and chiller
energy reward efficiency.
""")
        rows = []
        for name, lv in LEVELS.items():
            q = lv["p"]
            rows.append((name, f"{q['T_amb']:.0f} / {q['dew']:.0f}", f"{q['P_pad']:.0f} / {q['P_flight']:.0f}",
                         f"{q['T_min']:.0f} to {q['T_lim']:.0f}", f"{q['t_gap'] / 60:.0f}", f"{q['Q_aero']:.0f}"))
        st.markdown("### Mission settings")
        st.dataframe(pd.DataFrame(rows, columns=["Mission", "Ambient / dew point [C]", "Power pad / flight [W]",
                                                 "Allowed range [C]", "Release before liftoff [min]",
                                                 "Peak aero heating [W]"]),
                     hide_index=True, width="stretch")
        st.markdown(r"""
### Honest limits of the game rules
* The limits and mission settings are teaching values chosen so each mission has a
  narrow window between "too warm" and "too cold". They are not qualification data for
  real hardware.
* The condensation test assumes the compartment air is at the pad dew point. Real
  vehicles often purge the compartment with dry nitrogen, which lowers the dew point.
* The coolant is modeled as pure water. A water-glycol mix would lower the freezing
  point but also lower $c_p$.

### How the 3D views work
* Both 3D views use three.js (WebGL) inside the Streamlit page. Python sends the
  simulated time histories as JSON; JavaScript only draws and animates them.
* **Launch game:** the mission clock is compressed (pre-chill about 7 s, release about
  3.5 s, ascent 14 s). Temperatures on the HUD are interpolated from the model output.
  Rocket altitude and pitch are a visual profile, not a trajectory simulation.
* **3D system diagram:** each part's color is its temperature at the selected time.
  Clicking a part shows its role, its governing equation from this page, and its
  values at that time.
""")
