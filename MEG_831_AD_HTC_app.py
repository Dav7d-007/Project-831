"""
AD-HTC Fuel-Enhanced Gas Cycle — Course Project App v5
+ Reactor wall material selector in Tab 5
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Optimization of AD-HTC Fuel-Enhanced Gas Cycle Reactor",
    page_icon="⚙️", layout="wide", initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;600&family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500;9..40,600&display=swap');
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  .main { background: #faf7f4; }
  .card { background:white; border-radius:6px; padding:14px 18px; border:1px solid #e8ddd0;
          box-shadow:0 1px 5px rgba(120,53,15,0.06); margin-bottom:12px; }
  .big-num { font-size:2rem; font-weight:600; color:#1c0a00; line-height:1; font-family:'JetBrains Mono',monospace; }
  .big-label { font-size:0.74rem; color:#78716c; margin-top:3px; }
  .badge-green  { background:#d8f0e0; color:#14532d; padding:3px 10px; border-radius:3px; font-size:0.74rem; font-weight:600; }
  .badge-orange { background:#fdf0e0; color:#78350f; padding:3px 10px; border-radius:3px; font-size:0.74rem; font-weight:600; }
  .badge-blue   { background:#dbeafe; color:#1e40af; padding:3px 10px; border-radius:3px; font-size:0.74rem; font-weight:600; }
  .sec-title { font-size:1.05rem; font-weight:700; color:#1c0a00; font-family:'Spectral',serif; font-style:italic;
               border-left:4px solid #92400e; padding-left:10px; margin-bottom:10px; }
  div.stButton > button { background:#78350f !important; color:#fef8f0 !important; font-weight:600 !important;
    border-radius:4px !important; padding:10px 28px !important; border:none !important;
    font-size:0.9rem !important; width:100% !important; letter-spacing:0.06em !important; text-transform:uppercase !important; }
  div.stButton > button:hover { background:#92400e !important; }
  .stTabs [data-baseweb="tab-list"] { gap:3px; border-bottom:2px solid #e8ddd0 !important; }
  .stTabs [data-baseweb="tab"] { border-radius:5px 5px 0 0 !important; font-weight:600 !important;
    font-size:0.83rem !important; padding:8px 14px !important; color:#78716c !important; background:#f5ede4 !important; }
  .stTabs [aria-selected="true"] { background:#78350f !important; color:#fef8f0 !important; }
  hr { border-color:#e8ddd0 !important; }
  section[data-testid="stSidebar"] > div { background:#1c0a00 !important; }
  section[data-testid="stSidebar"] label { color:#d4b896 !important; }
  section[data-testid="stSidebar"] p { color:#d4b896 !important; }
  section[data-testid="stSidebar"] h2 { color:#f0dfc0 !important; font-family:'Spectral',serif !important; }
  section[data-testid="stSidebar"] .stMarkdown { color:#d4b896 !important; }
  .explain-box { background:#fff8f0; border-left:4px solid #b45309; border-radius:0 6px 6px 0;
                 padding:12px 16px; margin-bottom:14px; font-size:0.88rem; color:#3d1f00; line-height:1.7; }
  .layer-card { background:white; border-radius:8px; padding:14px 16px; border:1px solid #e8ddd0;
                text-align:center; box-shadow:0 1px 4px rgba(120,53,15,0.07); }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# FEEDSTOCK DATA
# ══════════════════════════════════════════════════════════
FEEDSTOCK_DATA = {
    "1. Sewage Sludge":    {"moisture_lean_pct":(0.85,0.90),"htc_suitability":0.55,"biogas_yield_base":0.82,"ash_content":0.18,"volatile_matter":0.55,"htc_energy_MJ":16.0,"optimal_ad_moisture":0.92,"yield_note":"High methane potential; 70%+ VS removal in AD.","ad_path":"AD-preferred — very high moisture suits anaerobic digestion."},
    "2. Food Waste":       {"moisture_lean_pct":(0.60,0.75),"htc_suitability":0.70,"biogas_yield_base":0.95,"ash_content":0.06,"volatile_matter":0.50,"htc_energy_MJ":18.5,"optimal_ad_moisture":0.85,"yield_note":"Very high yield (0.42 m3 CH4/kg VS); highly biodegradable.","ad_path":"Excellent in AD; can also run lean HTC when dried."},
    "3. Pig/Cattle Manure":{"moisture_lean_pct":(0.80,0.85),"htc_suitability":0.60,"biogas_yield_base":0.75,"ash_content":0.14,"volatile_matter":0.48,"htc_energy_MJ":14.0,"optimal_ad_moisture":0.93,"yield_note":"Good nutrient recovery; AD-HTC integration increases energy recovery ~30%.","ad_path":"Best split: wet fraction to AD, dried fraction to HTC."},
    "4. Wood Chips":       {"moisture_lean_pct":(0.10,0.25),"htc_suitability":0.97,"biogas_yield_base":0.40,"ash_content":0.04,"volatile_matter":0.80,"htc_energy_MJ":27.0,"optimal_ad_moisture":0.80,"yield_note":"Better for HTC; produces high-energy hydrochar (25-29 MJ/kg).","ad_path":"HTC-optimal — very dry, produces premium hydrochar."},
    "5. Corn Stover":      {"moisture_lean_pct":(0.15,0.30),"htc_suitability":0.92,"biogas_yield_base":0.52,"ash_content":0.07,"volatile_matter":0.76,"htc_energy_MJ":22.0,"optimal_ad_moisture":0.82,"yield_note":"High cellulose content; HTC effectively breaks down tough fibres.","ad_path":"HTC-preferred — cellulose structure benefits from steam attack."},
    "6. Grass Clippings":  {"moisture_lean_pct":(0.40,0.60),"htc_suitability":0.68,"biogas_yield_base":0.70,"ash_content":0.09,"volatile_matter":0.60,"htc_energy_MJ":17.0,"optimal_ad_moisture":0.80,"yield_note":"Fast-acting in AD; prone to clumping if too lean.","ad_path":"AD-preferred when fresh; dried clippings viable for HTC."},
    "7. Sugarcane Bagasse":{"moisture_lean_pct":(0.20,0.40),"htc_suitability":0.90,"biogas_yield_base":0.55,"ash_content":0.05,"volatile_matter":0.78,"htc_energy_MJ":20.0,"optimal_ad_moisture":0.83,"yield_note":"High lignocellulosic content; requires HTC steam attack to release gas.","ad_path":"HTC-optimal — lignocellulose breaks down under HTC pressure."},
    "8. Poultry Litter":   {"moisture_lean_pct":(0.30,0.50),"htc_suitability":0.72,"biogas_yield_base":0.65,"ash_content":0.16,"volatile_matter":0.52,"htc_energy_MJ":16.5,"optimal_ad_moisture":0.75,"yield_note":"High nitrogen; ammonia inhibition risk in AD.","ad_path":"Split recommended: lean fraction to HTC reduces N-inhibition risk."},
    "9. Fruit/Veg Waste":  {"moisture_lean_pct":(0.70,0.80),"htc_suitability":0.58,"biogas_yield_base":0.90,"ash_content":0.05,"volatile_matter":0.45,"htc_energy_MJ":15.0,"optimal_ad_moisture":0.90,"yield_note":"High sugar content; rapid biogas production in AD.","ad_path":"AD-preferred — high biodegradability favours digestion over HTC."},
    "10. Paper Sludge":    {"moisture_lean_pct":(0.75,0.85),"htc_suitability":0.75,"biogas_yield_base":0.50,"ash_content":0.20,"volatile_matter":0.42,"htc_energy_MJ":18.0,"optimal_ad_moisture":0.88,"yield_note":"High in fibres; perfect for structural hydrochar.","ad_path":"HTC creates dense hydrochar from fibre; high ash needs management."},
}
for _n, _f in FEEDSTOCK_DATA.items():
    lo, hi = _f["moisture_lean_pct"]
    _f["moisture_lean_mid"] = round((lo + hi) / 2, 3)

# ══════════════════════════════════════════════════════════
# REACTOR WALL MATERIAL DATA
# ══════════════════════════════════════════════════════════
WALL_MATERIALS = {
    "Carbon Steel (ASTM A516)": {
        "k": 50.0, "CTE": 12.0, "E": 200, "sigma_y": 260,
        "max_T_C": 425, "density": 7850, "corrosion_resistance": 0.45,
        "note": "Workhorse HTC vessel material — low cost, readily weldable. Requires internal lining or coating above ~280 degC. Susceptible to organic acid corrosion from process liquor.",
        "tag": "Standard", "tag_color": "#374151",
    },
    "Stainless Steel 316L": {
        "k": 16.0, "CTE": 16.0, "E": 193, "sigma_y": 170,
        "max_T_C": 870, "density": 7990, "corrosion_resistance": 0.82,
        "note": "Excellent corrosion resistance from Mo addition — preferred for process-liquor contact. Lower conductivity than carbon steel means better temperature gradient across the wall. Standard choice for pharmaceutical/food-grade HTC.",
        "tag": "Recommended", "tag_color": "#14532d",
    },
    "Duplex Stainless 2205": {
        "k": 19.0, "CTE": 13.0, "E": 200, "sigma_y": 450,
        "max_T_C": 300, "density": 7800, "corrosion_resistance": 0.88,
        "note": "Outstanding strength-to-weight ratio; good pitting and stress-corrosion resistance. Limit use below 300 degC to avoid sigma-phase embrittlement. Ideal for high-pressure HTC vessels.",
        "tag": "High-strength", "tag_color": "#1e40af",
    },
    "Hastelloy C-276": {
        "k": 10.2, "CTE": 11.2, "E": 205, "sigma_y": 285,
        "max_T_C": 1040, "density": 8890, "corrosion_resistance": 0.97,
        "note": "Premium Ni-Mo-Cr superalloy with near-universal corrosion resistance. Ideal for aggressive HTC environments with high volatile organic content or chloride-bearing feedstocks. Expensive but eliminates lining requirements.",
        "tag": "Premium", "tag_color": "#78350f",
    },
    "Titanium Grade 2": {
        "k": 16.4, "CTE": 8.6, "E": 105, "sigma_y": 275,
        "max_T_C": 315, "density": 4507, "corrosion_resistance": 0.95,
        "note": "Extremely low density and superb corrosion resistance. Low CTE reduces thermal mismatch with TBC coatings. Limited to ~315 degC before oxidation becomes significant. High cost; used where weight is critical.",
        "tag": "Lightweight", "tag_color": "#065f46",
    },
    "Inconel 625": {
        "k": 9.8, "CTE": 12.8, "E": 208, "sigma_y": 414,
        "max_T_C": 980, "density": 8440, "corrosion_resistance": 0.93,
        "note": "Ni-Cr-Mo superalloy with high fatigue and creep resistance. Low thermal conductivity naturally insulates the outer shell from process heat — beneficial when TBC coverage is partial. Excellent for cyclic-temperature HTC operation.",
        "tag": "High-temp", "tag_color": "#7c1d1d",
    },
    "Clad Steel (CS + 316L)": {
        "k": 35.0, "CTE": 13.5, "E": 195, "sigma_y": 230,
        "max_T_C": 600, "density": 7900, "corrosion_resistance": 0.78,
        "note": "Carbon-steel base bonded with a thin 316L stainless cladding layer. Combines structural economy of carbon steel with corrosion resistance of stainless. Common in large industrial HTC vessels. Effective conductivity is intermediate.",
        "tag": "Economy", "tag_color": "#4a148c",
    },
}

# ══════════════════════════════════════════════════════════
# PHYSICS MODELS
# ══════════════════════════════════════════════════════════
def biogas_yield_at_moisture(base, opt_m, m):
    sig = 0.07 if m >= opt_m else 0.12
    return base * max(0.05, np.exp(-0.5 * ((m - opt_m) / sig) ** 2))


def saturation_line():
    T_C = np.linspace(0, 374, 200); T_K = T_C + 273.15
    h_liq = 4.18 * T_C; h_fg = 2500 - 2.26 * T_C; h_vap = h_liq + h_fg
    s_liq = 4.18 * np.log(T_K / 273.15); s_fg = h_fg / T_K; s_vap = s_liq + s_fg
    return s_liq, h_liq, s_vap, h_vap


def rankine_cycle_states(T_boiler=300, T_condenser=45, eta_pump=0.80, eta_turbine=0.85):
    cp_w = 4.18; R_gas = 0.4615
    h1 = cp_w * T_condenser
    s1 = cp_w * np.log((T_condenser + 273.15) / 273.15)
    P_hi = 0.2 * (T_boiler / 100) ** 3; P_lo = 0.01 * (T_condenser / 45)
    h2 = h1 + (0.001 * (P_hi - P_lo) * 1000) / eta_pump; s2 = s1 + 0.02
    T3 = T_boiler + 273.15; h3 = 2500 + 1.8 * (T_boiler - 100)
    s3 = 6.9 + R_gas * np.log(T3 / 373.15)
    h4 = h3 - eta_turbine * (h3 - (h3 - (h3 - h1) * 0.78))
    s4 = s3 + (h4 - (h3 - (h3 - h1) * 0.78)) / (T_condenser + 273.15) + 0.15
    return ([s1, s2, s3, s4, s1], [h1, h2, h3, h4, h1],
            {"h_net": h3-h4-(h2-h1), "q_in": h3-h2,
             "efficiency": (h3-h4-(h2-h1))/(h3-h2)*100,
             "T_boiler": T_boiler, "T_condenser": T_condenser,
             "states": {"h1":h1,"h2":h2,"h3":h3,"h4":h4,"s1":s1,"s2":s2,"s3":s3,"s4":s4}})


def gas_cycle_T_H(T1_K=300, P_ratio=8, T3_K=1200, eta_comp=0.82, eta_turb=0.86):
    gamma = 1.4; cp = 1.005; R = 0.287
    T2s = T1_K * P_ratio ** ((gamma-1)/gamma)
    T2  = T1_K + (T2s - T1_K) / eta_comp
    T4s = T3_K / P_ratio ** ((gamma-1)/gamma)
    T4  = T3_K - eta_turb * (T3_K - T4s)
    dH_comp   = cp * (T2 - T1_K)
    dH_comb   = cp * (T3_K - T2)
    dH_turb   = cp * (T3_K - T4)
    dH_exhaust= cp * (T4 - T1_K)
    w_net = dH_turb - dH_comp
    eta   = w_net / dH_comb * 100
    H = [0, dH_comp, dH_comp + dH_comb, dH_comp + dH_comb - dH_turb,
         dH_comp + dH_comb - dH_turb - dH_exhaust]
    T = [T1_K, T2, T3_K, T4, T1_K]
    return T, H, {
        "T1":T1_K,"T2":T2,"T3":T3_K,"T4":T4,
        "dH_comp":round(dH_comp,1), "dH_comb":round(dH_comb,1),
        "dH_turb":round(dH_turb,1), "dH_exhaust":round(dH_exhaust,1),
        "w_net":round(w_net,1), "efficiency":round(eta,1),
        "P_ratio":P_ratio,
    }


# ══════════════════════════════════════════════════════════
# TBC MODEL
# ══════════════════════════════════════════════════════════
TBC_WEIGHTS = {
    "barrier":   (0.30, "Thermal resistance — primary TBC function (Bose 2007)"),
    "safety":    (0.20, "Structural SF >= 1.5 — ASME Sec. VIII"),
    "fouling":   (0.20, "Hydrochar adhesion — elevated at lean moisture (Funke & Ziegler 2010)"),
    "corrosion": (0.15, "Volatile organic attack on grain boundaries (Yan et al. 2017)"),
    "coverage":  (0.10, "Temperature margin — low constraint at 280 degC"),
    "shock":     (0.05, "Thermal shock — minor for slow HTC cycles (Clarke & Phillpot 2005)"),
}

REACTOR_MATERIALS = {
    "Yttria-Stabilised Zirconia (YSZ)":   {"k":2.0, "CTE":10.5,"E":210,"sigma_y":200,"max_T":1200,"char_adhesion":0.85,"corrosion_resistance":0.80},
    "Alumina (Al2O3)":                     {"k":30.0,"CTE":8.0, "E":400,"sigma_y":300,"max_T":1600,"char_adhesion":0.70,"corrosion_resistance":0.90},
    "Mullite (3Al2O3-2SiO2)":             {"k":6.0, "CTE":5.3, "E":220,"sigma_y":150,"max_T":1400,"char_adhesion":0.75,"corrosion_resistance":0.78},
    "Lanthanum Zirconate (La2Zr2O7)":     {"k":1.5, "CTE":9.1, "E":175,"sigma_y":180,"max_T":1300,"char_adhesion":0.90,"corrosion_resistance":0.85},
    "Zirconia-Ceria (ZrO2-CeO2)":         {"k":1.8, "CTE":11.0,"E":190,"sigma_y":190,"max_T":1100,"char_adhesion":0.82,"corrosion_resistance":0.75},
    "Calcium Zirconate (CaZrO3)":          {"k":3.2, "CTE":9.8, "E":200,"sigma_y":160,"max_T":1250,"char_adhesion":0.68,"corrosion_resistance":0.70},
    "Gadolinium Zirconate (Gd2Zr2O7)":    {"k":1.6, "CTE":10.4,"E":180,"sigma_y":175,"max_T":1350,"char_adhesion":0.92,"corrosion_resistance":0.88},
}


def compute_reactor_score(mat, thickness_mm, substrate_CTE=13.0,
                           T_reactor=260, moisture_fraction=0.15,
                           feedstock_ash=0.08, volatile_fraction=0.35):
    k=mat["k"]; CTE=mat["CTE"]; E=mat["E"]; t=thickness_mm/1000.0
    mp = max(0, (0.30-moisture_fraction)/0.30)
    T_eff = T_reactor*(1+0.15*mp); T_cool=80
    R_th  = t/k
    flux  = 1.5e5*(1+0.40*mp); dT=flux*R_th
    sig   = E*1e9*abs(CTE-substrate_CTE)*1e-6*(T_eff-T_cool)
    SF    = mat["sigma_y"]*1e6/max(sig,1)
    R_sh  = (mat["sigma_y"]*0.75)/(E*CTE*1e-6)
    Tcov  = min(1.0,max(0.0,0.5+(mat["max_T"]-T_eff)/T_eff))
    cp    = 0.40+0.60*mp
    foul  = min(1.0, mat["char_adhesion"]*(1-0.5*cp)+0.5*mat["char_adhesion"])
    corr  = mat["corrosion_resistance"]*(1-0.3*volatile_fraction)
    w = {k2:v[0] for k2,v in TBC_WEIGHTS.items()}
    total = (min(100,R_th*500)*w["barrier"] + min(100,SF*20)*w["safety"] +
             foul*100*w["fouling"] + corr*100*w["corrosion"] +
             Tcov*100*w["coverage"] + min(100,R_sh*0.05)*w["shock"])
    return {"R_thermal":round(R_th*1000,4),"delta_T_C":round(dT,1),
            "T_wall_effective_C":round(T_eff,1),"safety_factor":round(SF,2),
            "R_shock":round(R_sh,1),"fouling_score":round(foul*100,1),
            "corrosion_score":round(corr*100,1),"total_score":round(total,1)}


def card(html): st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)
def sec(t): st.markdown(f'<div class="sec-title">{t}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
st.markdown("""
<div style="background:linear-gradient(135deg,#1c0a00,#4a1e00);border-radius:8px;
     padding:22px 30px;margin-bottom:18px;border-left:5px solid #b45309;">
  <h1 style="color:#fef8f0;margin:0;font-size:1.6rem;font-weight:700;font-family:'Spectral',serif;">
    AD-HTC Fuel-Enhanced Gas Cycle
  </h1>
  <p style="color:#d4b896;margin:6px 0 0;font-size:0.88rem;letter-spacing:0.03em;">
    DAVID ALAMU &nbsp;·&nbsp; 259044019 &nbsp;·&nbsp; MEG 831 COURSE PROJECT &nbsp;·&nbsp; PROCESS FLOW ANALYSIS &nbsp;·&nbsp; THERMAL BARRIER OPTIMISATION
  </p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## System Parameters")
    st.markdown("**Feedstock**")
    feedstock_name = st.selectbox("Select Feedstock", list(FEEDSTOCK_DATA.keys()), index=3)
    fd = FEEDSTOCK_DATA[feedstock_name]
    htc_lo, htc_hi = fd["moisture_lean_pct"]
    st.markdown(f"""
    <div style="background:#2a0e00;border-radius:5px;padding:9px 12px;margin:5px 0 8px;font-size:0.76rem;color:#d4b896;line-height:1.6;">
    <b style="color:#f0dfc0;">HTC Lean Range:</b> {htc_lo*100:.0f}-{htc_hi*100:.0f}% moisture<br>
    <b style="color:#f0dfc0;">HTC Suitability:</b> {"*"*round(fd["htc_suitability"]*5)}{"o"*(5-round(fd["htc_suitability"]*5))}<br>
    <b style="color:#f0dfc0;">Hydrochar HHV:</b> {fd["htc_energy_MJ"]} MJ/kg
    </div>""", unsafe_allow_html=True)

    override = st.checkbox("Override feedstock properties", value=False)
    if override:
        moisture_frac = st.slider("Moisture Fraction", 0.05, 0.30, float(fd["moisture_lean_mid"]), 0.01)
        feedstock_ash = st.slider("Ash Content", 0.02, 0.25, float(fd["ash_content"]), 0.01)
        volatile_frac = st.slider("Volatile Matter", 0.10, 0.90, float(fd["volatile_matter"]), 0.05)
    else:
        moisture_frac = fd["moisture_lean_mid"]
        feedstock_ash = fd["ash_content"]
        volatile_frac = fd["volatile_matter"]
        st.markdown(f"""<div style="background:#2a0e00;border-radius:5px;padding:7px 12px;margin-bottom:7px;font-size:0.76rem;color:#d4b896;">
        Moisture: <b style="color:#f0dfc0;">{moisture_frac*100:.1f}%</b> &nbsp;|&nbsp;
        Ash: <b style="color:#f0dfc0;">{feedstock_ash*100:.0f}%</b> &nbsp;|&nbsp;
        Volatiles: <b style="color:#f0dfc0;">{volatile_frac*100:.0f}%</b></div>""", unsafe_allow_html=True)

    badge = ('<span class="badge-orange">Very Dry</span>' if moisture_frac < 0.15 else
             '<span class="badge-blue">Moisture-lean</span>' if moisture_frac < 0.22 else
             '<span class="badge-green">Borderline lean</span>')
    st.markdown(badge, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**HTC Steam Cycle**")
    T_boiler    = st.slider("Boiler Temp (degC)", 150, 500, 300, 10)
    T_condenser = st.slider("Condenser Temp (degC)", 30, 80, 45, 5)
    eta_pump    = st.slider("Pump Efficiency (%)", 60, 99, 80, 1) / 100
    eta_turbine = st.slider("Turbine Efficiency (%)", 60, 99, 85, 1) / 100

    st.markdown("---")
    st.markdown("**Gas Cycle (Brayton)**")
    T_inlet    = st.slider("Compressor Inlet Temp (K)", 280, 320, 300, 5)
    P_ratio    = st.slider("Pressure Ratio", 4, 20, 8, 1)
    T_combust  = st.slider("Combustion Temp (K)", 900, 1600, 1200, 50)
    eta_comp   = st.slider("Compressor Efficiency (%)", 60, 95, 82, 1) / 100
    eta_turb_g = st.slider("Gas Turbine Efficiency (%)", 60, 95, 86, 1) / 100
    mdot_gas   = st.slider("Mass Flow Rate (kg/s)", 0.5, 20.0, 5.0, 0.5)

    st.markdown("---")
    st.markdown("**Thermal Barrier Coating**")
    tb_material   = st.selectbox("TBC Material", list(REACTOR_MATERIALS.keys()))
    tb_thickness  = st.slider("Coating Thickness (mm)", 0.1, 3.0, 0.5, 0.1)
    substrate_CTE = st.slider("Substrate CTE (1e-6/K)", 8.0, 18.0, 13.0, 0.5)
    T_reactor_op  = st.slider("Reactor Operating Temp (degC)", 180, 350, 260, 10)

    # ── Reactor Wall Material ────────────────────────────────
    st.markdown("---")
    st.markdown("**Reactor Wall Material**")
    wall_material_name = st.selectbox(
        "Select Wall Material",
        list(WALL_MATERIALS.keys()),
        index=0,
        help="The structural material of the reactor pressure vessel wall. Affects heat conduction, thermal stress, and corrosion behaviour."
    )
    wm_sb = WALL_MATERIALS[wall_material_name]
    over_temp_warn = T_reactor_op > wm_sb["max_T_C"]
    
    st.markdown(f"""
    <div style="background:#2a0e00;border-radius:5px;padding:9px 12px;margin:5px 0 8px;font-size:0.76rem;color:#d4b896;line-height:1.7;">
    <b style="color:#f0dfc0;">Tag:</b> <span style="background:{wm_sb['tag_color']};color:white;padding:2px 6px;border-radius:3px;">{wm_sb['tag']}</span><br>
    <b style="color:#f0dfc0;">Conductivity:</b> {wm_sb['k']} W/m·K<br>
    <b style="color:#f0dfc0;">Yield Strength:</b> {wm_sb['sigma_y']} MPa<br>
    <b style="color:#f0dfc0;">Max Service Temp:</b> {wm_sb['max_T_C']} degC<br>
    <b style="color:#f0dfc0;">Density:</b> {wm_sb['density']} kg/m³<br>
    <b style="color:#f0dfc0;">Corrosion:</b> {'Poor' if wm_sb['corrosion_resistance'] < 0.5 else 'Moderate' if wm_sb['corrosion_resistance'] < 0.7 else 'Good' if wm_sb['corrosion_resistance'] < 0.85 else 'Excellent'}
    </div>""", unsafe_allow_html=True)
    
    if over_temp_warn:
        st.markdown(f'<span class="badge-orange">⚠️ Reactor ({T_reactor_op} degC) exceeds max ({wm_sb["max_T_C"]} degC)!</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-green">✅ Within temperature limits</span>', unsafe_allow_html=True)

    st.button("ANALYSE SYSTEM")


# ══════════════════════════════════════════════════════════
# COMPUTE
# ══════════════════════════════════════════════════════════
s_steam, h_steam, steam_m = rankine_cycle_states(T_boiler, T_condenser, eta_pump, eta_turbine)
T_gas, H_gas, gas_m = gas_cycle_T_H(T_inlet, P_ratio, T_combust, eta_comp, eta_turb_g)

mat_names = list(REACTOR_MATERIALS.keys())
reactor_scores = {mn: compute_reactor_score(REACTOR_MATERIALS[mn], tb_thickness,
                  substrate_CTE, T_reactor_op, moisture_frac, feedstock_ash, volatile_frac)
                  for mn in mat_names}
cur_r  = reactor_scores[tb_material]
best_m = max(reactor_scores, key=lambda m: reactor_scores[m]["total_score"])

fnames   = list(FEEDSTOCK_DATA.keys())
short_fn = [n.split(". ")[1] for n in fnames]

# ══════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "System Schematic",
    "h-s Chart (Steam)",
    "T-H Chart (Gas)",
    "Feedstock & Biogas",
    "Reactor Temperature",
])

# ──────────────────────────────────────────────────────────
# TAB 1 — SCHEMATIC
# ──────────────────────────────────────────────────────────
with tab1:
    sec("AD-HTC Fuel-Enhanced Gas Power Cycle — Process Flow")

    fig = go.Figure()
    fig.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[0,100]),
                      yaxis=dict(visible=False, range=[0,80]),
                      height=700, margin=dict(l=0,r=0,t=10,b=0), showlegend=False)

    C_BOX = "#333333"; C_STEAM = "#1565c0"; C_BIO = "#1b5e20"; C_TURBO = "#4a148c"

    def bx(x0,y0,x1,y1,lines,bg="#fff",border="#333",fs=9.5):
        fig.add_shape(type="rect",x0=x0,y0=y0,x1=x1,y1=y1,fillcolor=bg,line=dict(color=border,width=1.8))
        fig.add_annotation(x=(x0+x1)/2,y=(y0+y1)/2,text="<br>".join(lines),
                           showarrow=False,font=dict(size=fs,color="#111"),align="center")
    def ln(x0,y0,x1,y1,c="#222",w=1.8,d="solid"):
        fig.add_shape(type="line",x0=x0,y0=y0,x1=x1,y1=y1,line=dict(color=c,width=w,dash=d))
    def arr(x0,y0,x1,y1,c="#222",w=2.0):
        fig.add_annotation(x=x1,y=y1,ax=x0,ay=y0,xref="x",yref="y",axref="x",ayref="y",
                           showarrow=True,arrowhead=2,arrowsize=1.2,arrowwidth=w,arrowcolor=c)
    def lb(x,y,t,sz=8,c="#333",bg=None):
        kw=dict(bgcolor=bg,borderpad=2) if bg else {}
        fig.add_annotation(x=x,y=y,text=t,showarrow=False,font=dict(size=sz,color=c),align="center",**kw)
    def circ(cx,cy,r,fill,border):
        fig.add_shape(type="circle",x0=cx-r,y0=cy-r,x1=cx+r,y1=cy+r,fillcolor=fill,line=dict(color=border,width=1.8))

    bx(6,58,22,72,["Biomass Feedstock","Homogenizer"],bg="#f0fff4",border="#2e7d32")
    bx(28,64,40,72,["Boiler"],bg="#fff8e1",border="#f57f17",fs=10)
    bx(72,58,84,72,["AD"],bg="#e8eaf6",border="#3949ab",fs=13)
    bx(28,47,40,58,["Reactor"],bg="#fff3e0",border="#e65100",fs=10)
    bx(50,50,68,62,["Enhanced","Biogas","Collector"],bg="#e8f5e9",border="#2e7d32")
    bx(33,27,65,40,["Biogas Combustion Chamber"],bg="#fce4ec",border="#880e4f",fs=10)
    circ(24,58,2.5,"#e3f2fd",C_STEAM); lb(24,58,"+",13,C_STEAM); lb(24,53.5,"Pump",7.5,C_STEAM)
    fig.add_shape(type="path",path="M 8 9 L 8 17 L 22 15 L 22 11 Z",fillcolor="#ede7f6",line=dict(color=C_TURBO,width=2))
    lb(15,13,"Compressor",9,C_TURBO)
    fig.add_shape(type="path",path="M 66 11 L 66 15 L 84 17 L 84 9 Z",fillcolor="#fce4ec",line=dict(color="#880e4f",width=2))
    lb(75,13,"Turbine",9,"#880e4f")
    circ(90,13,3,"#fffde7","#f9a825"); lb(90,13,"*",12,"#f57f00")
    ln(4,13,8,13,C_BOX,1.2,"dashdot"); ln(22,13,66,13,C_BOX,1.2,"dashdot"); ln(84,13,87,13,C_BOX,1.2,"dashdot")

    arr(0,65,6,65,C_BOX); lb(0,67.5,"Biomass\nFeedstock",8,C_BOX)
    ln(14,72,14,76,C_BOX); ln(14,76,78,76,C_BOX); arr(78,76,78,72,C_BOX)
    lb(46,77.5,"Moisture-rich Biomass Feedstock",8.5,C_BOX)
    ln(14,58,14,44,C_BOX); ln(14,44,29,44,C_BOX); arr(29,44,34,47,C_BOX)
    lb(14,41,"Moisture-lean\nBiomass Feedstock",8,C_BOX)
    arr(22,67,28,67,C_BOX)
    ln(34,72,34,74,C_STEAM); ln(34,74,24,74,C_STEAM); ln(24,74,24,60.5,C_STEAM)
    lb(38,75.5,"HTC Steam Cycle",8,C_STEAM,"#e3f2fd")
    arr(24,55.5,28,52.5,C_STEAM); arr(34,64,34,58,C_STEAM)
    arr(40,52.5,50,55,C_BIO,2)
    arr(34,47,34,40,C_BOX)
    lb(34,42.5,"Volatile Matters\n& Feedstock Waste",7.5,C_BOX)
    ln(76,58,76,64); ln(76,64,59,64,C_BOX); arr(59,64,59,62,C_BOX)
    arr(59,50,54,40,C_BIO,2)
    arr(68,56,80,56,C_BIO); lb(91,56,"Biogas Distribution\nto Building\nEnvelopes",8,C_BIO)
    arr(0,13,8,13,C_BOX); lb(0,11,"Air",9,C_BOX)
    ln(22,13,25,13,C_TURBO); ln(25,13,25,33.5,C_TURBO); arr(25,33.5,33,33.5,C_TURBO)
    arr(65,33.5,66,13,"#880e4f",2)
    arr(84,13,87,13,"#f57f00",2)
    ln(84,9,84,4,C_BOX); arr(78,4,84,4,C_BOX); lb(72,4,"Exhaust Gases",8.5,C_BOX)
    ln(84,9,84,6,C_BOX,1.2,"dot"); ln(8,9,8,6,C_BOX,1.2,"dot"); ln(8,6,84,6,C_BOX,1.2,"dot")
    lb(50,22,"<b>AD-HTC Fuel-Enhanced Gas Power Cycle</b>",13,"#1c0a00")

    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1: card("<b>Moisture-Rich to AD</b><br>High-moisture biomass digested anaerobically to biogas (CH4 + CO2). Effluent to Enhanced Biogas Collector.")
    with c2: card("<b>Moisture-Lean to HTC Reactor</b><br>Dry biomass processed at 180-280 degC under pressure to hydrochar + volatile gases. Heat recirculated via HTC Steam Cycle.")
    with c3: card("<b>Brayton Gas Cycle</b><br>Biogas fuels Combustion Chamber to drives Turbine to Compressor shaft. Surplus biogas piped to building envelopes.")

# ──────────────────────────────────────────────────────────
# TAB 2 — h-s CHART
# ──────────────────────────────────────────────────────────
with tab2:
    sec("h-s Diagram (Mollier) — HTC Steam Cycle")

    s_liq, h_liq, s_vap, h_vap = saturation_line()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=np.concatenate([s_liq, s_vap[::-1]]),
        y=np.concatenate([h_liq, h_vap[::-1]]),
        fill="toself", fillcolor="rgba(186,230,253,0.3)",
        line=dict(color="#0ea5e9",width=2), name="Saturation Dome"))
    fig2.add_trace(go.Scatter(
        x=s_steam, y=h_steam, mode="lines+markers+text",
        line=dict(color="#92400e",width=3),
        marker=dict(size=12,color="#92400e",line=dict(color="white",width=2)),
        text=["1","2","3","4",""], textposition="top right",
        textfont=dict(size=13,color="#92400e"), name="Rankine Cycle",
        hovertext=["Pump inlet","Pump outlet","Boiler outlet","Turbine outlet",""], hoverinfo="text"))
    for i,(si,hi,lbl_t) in enumerate(zip(s_steam[:4],h_steam[:4],
                                          ["Pump Inlet","After Pump","After Boiler","After Turbine"])):
        fig2.add_annotation(x=si,y=hi,text=lbl_t,showarrow=True,arrowhead=1,arrowcolor="#94a3b8",
                            font=dict(size=9,color="#475569"),bgcolor="white",bordercolor="#cbd5e1",
                            borderwidth=1,borderpad=3,ax=20*(1 if i%2==0 else -1),ay=-28)
    T_H_K = T_boiler+273.15; T_C_K = T_condenser+273.15
    eta_carnot = (1-T_C_K/T_H_K)*100
    fig2.update_layout(paper_bgcolor="white",plot_bgcolor="#f8fafc",
                       xaxis=dict(title="Entropy s (kJ/kg K)",gridcolor="#e2e8f0"),
                       yaxis=dict(title="Enthalpy h (kJ/kg)",gridcolor="#e2e8f0"),
                       height=420,legend=dict(orientation="h",y=-0.18),
                       font=dict(family="DM Sans"),margin=dict(l=60,r=20,t=20,b=60))
    col_c, col_m = st.columns([3,1])
    with col_c: st.plotly_chart(fig2, use_container_width=True)
    with col_m:
        eff = steam_m["efficiency"]
        card(f'<div class="big-num">{eff:.1f}%</div><div class="big-label">Thermal Efficiency</div>')
        card(f'<div class="big-num">{steam_m["h_net"]:.0f}</div><div class="big-label">Net Work (kJ/kg)</div>')
        card(f'<div class="big-num">{steam_m["q_in"]:.0f}</div><div class="big-label">Heat Input (kJ/kg)</div>')
        card(f'<div class="big-num">{eta_carnot:.1f}%</div><div class="big-label">Carnot Limit</div>')
        st.markdown(('<span class="badge-green">Good</span>' if eff>35 else
                     '<span class="badge-orange">Low — raise T_boiler</span>'), unsafe_allow_html=True)
    card(f"<b>Key:</b> 1 to 2 Pump | 2 to 3 Boiler | 3 to 4 Turbine expansion | 4 to 1 Condenser. "
         f"Efficiency {eff:.1f}% vs Carnot {eta_carnot:.1f}%.")

# ──────────────────────────────────────────────────────────
# TAB 3 — T-H CHART
# ──────────────────────────────────────────────────────────
with tab3:
    sec("T-H Diagram — Gas Cycle (Brayton)")

    card(f"""<b>T-H diagram</b>: plots temperature (K) against cumulative enthalpy transfer per unit mass (kJ/kg).
    Net work W_net = turbine dH - compressor dH. Mass flow = {mdot_gas} kg/s.""")

    T_gi, H_gi, _ = gas_cycle_T_H(T_inlet, P_ratio, T_combust, 1.0, 1.0)

    fig3 = go.Figure()
    H_comb_start = gas_m["dH_comp"]; H_comb_end = gas_m["dH_comp"] + gas_m["dH_comb"]
    fig3.add_trace(go.Scatter(x=[H_comb_start, H_comb_end, H_comb_end, H_comb_start],
        y=[gas_m["T2"], gas_m["T3"], gas_m["T2"], gas_m["T2"]],
        fill="toself", fillcolor="rgba(255,100,100,0.09)",
        line=dict(color="rgba(0,0,0,0)"), name="Q_in area", showlegend=True, hoverinfo="skip"))
    fig3.add_trace(go.Scatter(x=H_gi, y=T_gi, mode="lines",
        line=dict(color="#94a3b8",width=1.5,dash="dash"), name="Ideal (eta=1.0)", opacity=0.7))
    fig3.add_trace(go.Scatter(x=H_gas, y=T_gas, mode="lines+markers",
        line=dict(color="#92400e",width=3),
        marker=dict(size=11,color="#92400e",line=dict(color="white",width=2)),
        name="Real Brayton Cycle",
        hovertemplate="H=%{x:.1f} kJ/kg | T=%{y:.0f} K<extra></extra>"))

    for txt, hx, ty, side in [("T1 Inlet",H_gas[0],T_gas[0],1),("T2 Post-comp",H_gas[1],T_gas[1],-1),
                                ("T3 Post-comb",H_gas[2],T_gas[2],1),("T4 Post-turb",H_gas[3],T_gas[3],-1)]:
        fig3.add_annotation(x=hx,y=ty,text=txt,showarrow=True,arrowhead=1,arrowcolor="#94a3b8",
                            font=dict(size=9,color="#475569"),bgcolor="white",bordercolor="#cbd5e1",
                            borderwidth=1,borderpad=3,ax=45*side,ay=-30)

    C_TURBO = "#4a148c"
    for hx,ty,txt,col in [
        ((H_gas[0]+H_gas[1])/2,(T_gas[0]+T_gas[1])/2,f"1-2 Compression<br>dH={gas_m['dH_comp']:.0f} kJ/kg",C_TURBO),
        ((H_gas[1]+H_gas[2])/2,(T_gas[1]+T_gas[2])/2,f"2-3 Combustion<br>Q_in={gas_m['dH_comb']:.0f} kJ/kg","#880e4f"),
        ((H_gas[2]+H_gas[3])/2,(T_gas[2]+T_gas[3])/2,f"3-4 Expansion<br>dH={gas_m['dH_turb']:.0f} kJ/kg","#880e4f"),
        ((H_gas[3]+H_gas[4])/2,(T_gas[3]+T_gas[4])/2,f"4-1 Exhaust<br>Q_out={gas_m['dH_exhaust']:.0f} kJ/kg","#374151"),
    ]:
        fig3.add_annotation(x=hx,y=ty,text=txt,showarrow=False,font=dict(size=8,color=col),
                            bgcolor="rgba(255,255,255,0.88)",bordercolor=col,borderwidth=1,borderpad=3)

    fig3.add_annotation(x=(H_gas[1]+H_gas[2])/2,y=T_gas[0]+30,
        text=f"<b>W_net = {gas_m['w_net']:.0f} kJ/kg ({gas_m['w_net']*mdot_gas:.0f} kW)</b>",
        showarrow=False,font=dict(size=10,color="#14532d"),
        bgcolor="#dcfce7",bordercolor="#14532d",borderwidth=1.5,borderpad=4)

    fig3.update_layout(paper_bgcolor="white",plot_bgcolor="#f8fafc",
        xaxis=dict(title="Cumulative specific enthalpy transfer dH (kJ/kg)",gridcolor="#e2e8f0"),
        yaxis=dict(title="Temperature T (K)",gridcolor="#e2e8f0"),
        height=470,legend=dict(orientation="h",y=-0.15),
        font=dict(family="DM Sans"),margin=dict(l=60,r=20,t=20,b=60))

    col_c3, col_m3 = st.columns([3,1])
    with col_c3: st.plotly_chart(fig3, use_container_width=True)
    with col_m3:
        geff = gas_m["efficiency"]
        card(f'<div class="big-num">{geff:.1f}%</div><div class="big-label">Thermal Efficiency</div>')
        card(f'<div class="big-num">{gas_m["w_net"]:.0f}</div><div class="big-label">Net Work (kJ/kg)</div>')
        card(f'<div class="big-num">{gas_m["w_net"]*mdot_gas:.0f}</div><div class="big-label">Net Power (kW)</div>')
        card(f'<div class="big-num">{gas_m["dH_comb"]:.0f}</div><div class="big-label">Q_in (kJ/kg)</div>')
        card(f'<div class="big-num">{gas_m["T2"]:.0f} K</div><div class="big-label">T2 After Compressor</div>')
        card(f'<div class="big-num">{gas_m["T4"]:.0f} K</div><div class="big-label">T4 After Turbine</div>')
        st.markdown(('<span class="badge-green">Good</span>' if geff>35 else
                     '<span class="badge-blue">Moderate</span>' if geff>25 else
                     '<span class="badge-orange">Low</span>'), unsafe_allow_html=True)

    st.markdown("---")
    sec("Energy Balance Summary")
    eb_data = {
        "Process": ["1-2 Compression","2-3 Combustion","3-4 Expansion","4-1 Exhaust","Net Work"],
        "dH (kJ/kg)": [f"+{gas_m['dH_comp']:.1f}",f"+{gas_m['dH_comb']:.1f}",f"+{gas_m['dH_turb']:.1f}",f"-{gas_m['dH_exhaust']:.1f}",f"{gas_m['w_net']:.1f}"],
        f"Power at {mdot_gas} kg/s (kW)": [f"{gas_m['dH_comp']*mdot_gas:.0f}",f"{gas_m['dH_comb']*mdot_gas:.0f}",f"{gas_m['dH_turb']*mdot_gas:.0f}",f"{gas_m['dH_exhaust']*mdot_gas:.0f}",f"{gas_m['w_net']*mdot_gas:.0f}"],
        "T_start (K)":[f"{gas_m['T1']:.0f}",f"{gas_m['T2']:.0f}",f"{gas_m['T3']:.0f}",f"{gas_m['T4']:.0f}","--"],
        "T_end (K)":[f"{gas_m['T2']:.0f}",f"{gas_m['T3']:.0f}",f"{gas_m['T4']:.0f}",f"{gas_m['T1']:.0f}","--"],
    }
    st.dataframe(pd.DataFrame(eb_data), use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────
# TAB 4 — FEEDSTOCK & BIOGAS
# ──────────────────────────────────────────────────────────
with tab4:
    sec("How Much Biogas Does Each Feedstock Produce?")

    fd = FEEDSTOCK_DATA[feedstock_name]
    m_scan = np.linspace(0.30, 0.99, 500)
    sel_yields = [biogas_yield_at_moisture(fd["biogas_yield_base"], fd["optimal_ad_moisture"], m)*100 for m in m_scan]
    idx_peak = int(np.argmax(sel_yields))
    peak_moisture = float(m_scan[idx_peak]) * 100
    peak_yield = float(sel_yields[idx_peak])

    ad_moisture_pct = st.slider("Adjust moisture level going into the AD reactor (%)",
        min_value=30, max_value=99, value=int(fd["optimal_ad_moisture"]*100), step=1)
    ad_moisture = ad_moisture_pct / 100.0
    current_yield = biogas_yield_at_moisture(fd["biogas_yield_base"], fd["optimal_ad_moisture"], ad_moisture) * 100
    pct_of_peak = (current_yield / peak_yield * 100) if peak_yield > 0 else 0
    result_color = "#14532d" if pct_of_peak >= 85 else "#78350f" if pct_of_peak >= 60 else "#7f1d1d"
    result_badge = "Near-optimal" if pct_of_peak >= 85 else "Below optimal" if pct_of_peak >= 60 else "Poor yield"

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#faf3eb,#fff8f0);border-radius:10px;
         padding:22px 28px;border:2px solid #b45309;margin-bottom:16px;">
      <div style="font-size:0.82rem;color:#78716c;margin-bottom:4px;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;">
        {feedstock_name} at {ad_moisture_pct}% moisture
      </div>
      <div style="font-size:3rem;font-weight:700;color:{result_color};font-family:'JetBrains Mono',monospace;line-height:1.1;">
        {current_yield:.0f}%
      </div>
      <div style="font-size:1rem;color:#3d1f00;margin-top:4px;">
        of maximum possible biogas yield &nbsp;<span style="background:#f0fdf4;color:#14532d;padding:2px 10px;border-radius:3px;font-size:0.8rem;font-weight:700;">{result_badge}</span>
      </div>
      <div style="font-size:0.84rem;color:#78716c;margin-top:10px;">
        Best moisture for this feedstock: <b style="color:#92400e;">{peak_moisture:.0f}%</b> - peak yield <b style="color:#92400e;">{peak_yield:.0f}%</b>
      </div>
    </div>
    """, unsafe_allow_html=True)

    sec("Biogas Yield vs Moisture")
    fig_curve = go.Figure()
    good_zone_lo = next((m for m,y in zip(m_scan,sel_yields) if y >= peak_yield*0.80), None)
    good_zone_hi = next((m for m,y in reversed(list(zip(m_scan,sel_yields))) if y >= peak_yield*0.80), None)
    if good_zone_lo and good_zone_hi:
        fig_curve.add_vrect(x0=good_zone_lo*100, x1=good_zone_hi*100, fillcolor="rgba(22,163,74,0.10)",
            line_width=0, annotation_text="Sweet spot", annotation_position="top left",
            annotation_font_size=10, annotation_font_color="#14532d")
    fig_curve.add_trace(go.Scatter(x=[m*100 for m in m_scan], y=sel_yields, mode="lines",
        line=dict(color="#92400e",width=3), name=feedstock_name.split(". ")[1],
        hovertemplate="Moisture: %{x:.0f}%<br>Biogas yield: %{y:.0f}%<extra></extra>"))
    fig_curve.add_trace(go.Scatter(x=[peak_moisture], y=[peak_yield], mode="markers+text",
        marker=dict(symbol="star",size=18,color="#f59e0b",line=dict(color="#78350f",width=2)),
        text=[f"  Peak: {peak_yield:.0f}% at {peak_moisture:.0f}% moisture"],
        textposition="middle right", textfont=dict(size=11,color="#78350f"), showlegend=False))
    fig_curve.add_vline(x=ad_moisture_pct, line_dash="dash", line_color="#1d4ed8", line_width=2,
        annotation_text=f"Current: {current_yield:.0f}%", annotation_position="top right",
        annotation_font_color="#1d4ed8", annotation_font_size=11)
    fig_curve.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc",
        xaxis=dict(title="Moisture Content (%)", gridcolor="#e2e8f0", range=[28,102]),
        yaxis=dict(title="Biogas Yield (% of max)", gridcolor="#e2e8f0", range=[0,105]),
        height=380, showlegend=False, font=dict(family="DM Sans"), margin=dict(l=60,r=20,t=20,b=60))
    st.plotly_chart(fig_curve, use_container_width=True)

    st.markdown("---")
    sec("All Feedstocks — Peak Biogas Yield Comparison")
    fnames_all = list(FEEDSTOCK_DATA.keys())
    peak_data = []
    for fn in fnames_all:
        fd_r = FEEDSTOCK_DATA[fn]
        ys = [biogas_yield_at_moisture(fd_r["biogas_yield_base"], fd_r["optimal_ad_moisture"], m)*100 for m in m_scan]
        pk = max(ys); pm = float(m_scan[int(np.argmax(ys))])*100
        peak_data.append({"name":fn.split(". ")[1],"peak":pk,"opt_m":pm,"fn":fn})
    peak_data.sort(key=lambda x: x["peak"], reverse=True)

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=[d["name"] for d in peak_data], y=[d["peak"] for d in peak_data],
        marker_color=["#78350f" if d["fn"]==feedstock_name else "#d4b896" for d in peak_data],
        text=[f"{d['peak']:.0f}%" for d in peak_data], textposition="outside",
        hovertemplate="<b>%{x}</b><br>Peak yield: %{y:.0f}%<extra></extra>"))
    fig_bar.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc",
        xaxis=dict(title="", gridcolor="#e2e8f0", tickangle=-30),
        yaxis=dict(title="Peak Biogas Yield (%)", gridcolor="#e2e8f0", range=[0,115]),
        height=360, showlegend=False, font=dict(family="DM Sans",size=10), margin=dict(l=60,r=20,t=20,b=80))
    st.plotly_chart(fig_bar, use_container_width=True)

    best_fn_data = peak_data[0]
    st.success(f"Highest biogas potential: {best_fn_data['name']} — {best_fn_data['peak']:.0f}% yield at {best_fn_data['opt_m']:.0f}% moisture. "
               f"Selected feedstock {feedstock_name.split('. ')[1]} ranks #{next(i+1 for i,d in enumerate(peak_data) if d['fn']==feedstock_name)} of {len(fnames_all)}.")

    st.markdown("---")
    sec("TBC Coating Scores")
    mp = max(0,(0.30-moisture_frac)/0.30)
    T_wall_eff = T_reactor_op*(1+0.15*mp)
    card(f"Reactor at <b>{T_reactor_op} degC</b>. Dry feedstock ({moisture_frac*100:.0f}% moisture) raises effective wall temp to <b>{T_wall_eff:.0f} degC</b>.")

    mat_scores = sorted([(mn, reactor_scores[mn]["total_score"]) for mn in mat_names], key=lambda x: x[1], reverse=True)
    cols_tbc = st.columns(len(mat_names))
    for col_t, (mn, score) in zip(cols_tbc, mat_scores):
        is_sel = (mn == tb_material); is_best = (mn == best_m)
        border_c = "#78350f" if is_sel else "#22c55e" if is_best else "#e8ddd0"
        icon = "Selected " if is_sel else "Best " if is_best else ""
        short_name = mn.split("(")[0].strip()
        score_color = "#14532d" if score >= 60 else "#78350f" if score >= 40 else "#7f1d1d"
        with col_t:
            st.markdown(f"""<div style="background:white;border-radius:8px;padding:12px 10px;border:2px solid {border_c};
            text-align:center;margin-bottom:6px;">
            <div style="font-size:0.68rem;color:#78716c;line-height:1.3;min-height:32px;">{icon}{short_name}</div>
            <div style="font-size:1.6rem;font-weight:700;color:{score_color};font-family:'JetBrains Mono',monospace;">{score:.0f}</div>
            <div style="font-size:0.65rem;color:#a8a29e;">/ 100</div>
            </div>""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# TAB 5 — REACTOR TEMPERATURE (FIXED)
# ──────────────────────────────────────────────────────────
with tab5:
    wm = WALL_MATERIALS[wall_material_name]
    over_T = T_reactor_op > wm["max_T_C"]
    corr_rating = ("Excellent" if wm["corrosion_resistance"] >= 0.90 else
                   "Good" if wm["corrosion_resistance"] >= 0.75 else
                   "Moderate" if wm["corrosion_resistance"] >= 0.55 else "Poor")

    sec("How Heat Moves Through the Reactor Wall")
    card(f"<b>Current wall material:</b> {wall_material_name} — {wm['note']}")

    st.markdown("""
    <div class="explain-box">
    <b>What you are looking at:</b> A cross-section of the reactor cylinder viewed from above.
    The hot outer jacket heats the feedstock inside through several layers: the <b>reactor wall</b>
    (structural shell — selectable in sidebar), the <b>TBC coating</b> (main insulation layer),
    a <b>boundary layer</b> of slow-moving fluid, and finally the <b>feedstock core</b>.
    Different wall materials conduct heat at very different rates — compare how changing the
    wall material in the sidebar shifts the temperature drop profile below.
    </div>
    """, unsafe_allow_html=True)

    col_ctrl, col_map = st.columns([1, 2])

    with col_ctrl:
        st.markdown("**Reactor geometry**")
        R_outer   = st.slider("Reactor radius (mm)", 100, 500, 250, 10)
        wall_t    = st.slider("Wall thickness (mm)", 5, 30, 12, 1)
        tbc_t_vis = st.slider("Coating thickness (mm)", 0.1, 3.0, float(tb_thickness), 0.1)
        bound_t   = st.slider("Boundary layer (mm)", 0.5, 5.0, 2.0, 0.5)
        st.markdown("**Temperatures**")
        T_jacket  = st.slider("Heating jacket (degC)", 200, 450, 320, 10)
        T_core    = st.slider("Feedstock core target (degC)", 100, T_reactor_op, min(180, T_reactor_op-20), 5)
        show_iso  = st.checkbox("Show temperature contour lines", value=True)
        show_prof = st.checkbox("Show wall temperature profile", value=True)

        k_wall_used = wm["k"]
        k_tbc_c     = REACTOR_MATERIALS[tb_material]["k"]
        k_feed_c    = 0.4 + 0.8 * moisture_frac

        st.markdown(f"""<div style="background:#f5ede4;border-radius:5px;padding:9px 12px;margin-top:8px;font-size:0.82rem;color:#3d1f00;line-height:1.8;">
        <b>Layer conductivities:</b><br>
        Wall ({wall_material_name.split(' (')[0]}): <b>{k_wall_used} W/m·K</b>
        {'— very fast conductor' if k_wall_used > 30 else '— moderate conductor' if k_wall_used > 13 else '— low-k metal (good insulation)'}<br>
        TBC coating: <b>{k_tbc_c} W/m·K</b> — heat brake<br>
        Boundary layer: <b>0.6 W/m·K</b><br>
        Feedstock: <b>{k_feed_c:.2f} W/m·K</b>
        </div>""", unsafe_allow_html=True)

        # Wall stress check
        wall_cte = wm["CTE"]
        sig_wall = wm["E"] * 1e3 * abs(wall_cte - substrate_CTE) * 1e-6 * (T_jacket - T_core)
        wall_SF  = wm["sigma_y"] / max(sig_wall, 0.01)
        sf_color = "#14532d" if wall_SF >= 2.0 else "#78350f" if wall_SF >= 1.5 else "#7f1d1d"
        st.markdown(f"""<div style="background:#fff8f0;border-radius:5px;padding:9px 12px;margin-top:8px;font-size:0.82rem;color:#3d1f00;line-height:1.8;border-left:3px solid #b45309;">
        <b>Wall stress check:</b><br>
        Thermal stress: <b>{sig_wall:.1f} MPa</b><br>
        Yield strength: <b>{wm['sigma_y']} MPa</b><br>
        Safety factor: <b style="color:{sf_color};">{wall_SF:.2f}</b>
        {'  ✅ Safe' if wall_SF >= 1.5 else '  ⚠️ Risk of deformation'}<br>
        CTE mismatch vs substrate: <b>{abs(wall_cte - substrate_CTE):.1f} x10⁻⁶/K</b>
        </div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════
    # CORE THERMAL MODEL — single source of truth
    # All layer boundaries and temperatures computed once,
    # consistently used by BOTH the heatmap and the profile.
    # ══════════════════════════════════════════════════════
    R_o   = float(R_outer)          # outer jacket radius
    R_wi  = R_o   - wall_t          # inner face of wall
    R_ti  = max(R_wi - tbc_t_vis, R_wi * 0.30)   # inner face of TBC
    R_bi  = max(R_ti - bound_t,   R_ti * 0.30)   # inner edge of boundary layer
    R_core_inner = max(R_bi * 0.05, 1.0)          # small inner radius for log formula

    k_wall = wm["k"]
    k_bnd  = 0.6

    def Rcyl(ro, ri, k):
        """Cylindrical thermal resistance per unit length."""
        if ro > ri > 0 and k > 0:
            return np.log(ro / ri) / (2.0 * np.pi * k)
        return 1e-12

    R_wall = Rcyl(R_o,   R_wi,          k_wall)
    R_tbc  = Rcyl(R_wi,  R_ti,          k_tbc_c)
    R_bnd  = Rcyl(R_ti,  R_bi,          k_bnd)
    R_feed = Rcyl(R_bi,  R_core_inner,  k_feed_c)
    R_tot  = R_wall + R_tbc + R_bnd + R_feed

    # Total driving ΔT
    dT_total = float(T_jacket - T_core)

    # Interface temperatures — computed from resistance fractions
    T_wi_calc  = T_jacket - dT_total * (R_wall / R_tot)
    T_ti_calc  = T_wi_calc - dT_total * (R_tbc  / R_tot)
    T_bi_calc  = T_ti_calc - dT_total * (R_bnd  / R_tot)
    # T at R_core_inner matches T_core by construction

    # Individual drops (for display)
    dT_wall  = T_jacket  - T_wi_calc
    dT_tbc   = T_wi_calc - T_ti_calc
    dT_bnd   = T_ti_calc - T_bi_calc
    dT_feed  = T_bi_calc - T_core

    def T_at_r(r):
        """
        Interpolate temperature at radius r using the cylindrical resistance model.
        r = 0 is reactor centre; r = R_o is the outer jacket.
        Within each annular layer, T varies as A + B*ln(r) (exact solution for
        steady-state radial conduction), here approximated linearly in r for
        simplicity while keeping interface temperatures exact.
        """
        r = float(r)
        if r >= R_o:
            return float(T_jacket)
        elif r >= R_wi:
            # Wall layer: linear from T_jacket at R_o to T_wi_calc at R_wi
            frac = (R_o - r) / max(R_o - R_wi, 1e-6)
            return T_jacket - dT_wall * frac
        elif r >= R_ti:
            # TBC layer: linear from T_wi_calc at R_wi to T_ti_calc at R_ti
            frac = (R_wi - r) / max(R_wi - R_ti, 1e-6)
            return T_wi_calc - dT_tbc * frac
        elif r >= R_bi:
            # Boundary layer: linear from T_ti_calc at R_ti to T_bi_calc at R_bi
            frac = (R_ti - r) / max(R_ti - R_bi, 1e-6)
            return T_ti_calc - dT_bnd * frac
        else:
            # Feedstock core: linear from T_bi_calc at R_bi to T_core at centre
            frac = r / max(R_bi, 1e-6)
            return T_core + (T_bi_calc - T_core) * frac

    Tv = np.vectorize(T_at_r)

    with col_map:
        N  = 220
        xs = np.linspace(-R_o, R_o, N)
        ys = np.linspace(-R_o, R_o, N)
        XX, YY = np.meshgrid(xs, ys)
        RR = np.sqrt(XX**2 + YY**2)
        ZZ = np.where(RR <= R_o, Tv(np.minimum(RR, R_o)), np.nan)

        fig_t = go.Figure()
        fig_t.add_trace(go.Heatmap(
            x=xs, y=ys, z=ZZ,
            colorscale=[
                [0.00, "#1e3a8a"], [0.18, "#2563eb"], [0.35, "#0891b2"],
                [0.50, "#16a34a"], [0.65, "#ca8a04"], [0.80, "#dc2626"], [1.00, "#7c1d1d"],
            ],
            zmin=T_core, zmax=T_jacket,
            colorbar=dict(title=dict(text="Temp (°C)", font=dict(size=11)), thickness=15, len=0.75),
            hovertemplate="x:%{x:.1f} mm<br>y:%{y:.1f} mm<br>T:%{z:.1f} °C<extra></extra>",
        ))

        th = np.linspace(0, 2*np.pi, 360)
        for zr, zc, zd, zn in [
            (R_o,  "#78350f", "dot",  "Outer wall"),
            (R_wi, "#92400e", "dot",  "Inner wall face"),
            (R_ti, "#1d4ed8", "dot",  "Coating inner edge"),
            (R_bi, "#065f46", "dash", "Feedstock zone"),
        ]:
            if zr > 0:
                fig_t.add_trace(go.Scatter(
                    x=zr*np.cos(th), y=zr*np.sin(th), mode="lines",
                    line=dict(color=zc, width=1.4, dash=zd),
                    name=zn, showlegend=True, hoverinfo="skip",
                ))

        if show_iso:
            rf = np.linspace(0, R_o, 2000)
            Tf = Tv(rf)
            for iT in np.linspace(T_core + 5, T_jacket - 5, 8):
                for i in range(len(rf)-1):
                    if (Tf[i] - iT) * (Tf[i+1] - iT) <= 0:
                        r_i = rf[i] + (iT - Tf[i]) / (Tf[i+1] - Tf[i] + 1e-9) * (rf[i+1] - rf[i])
                        fig_t.add_trace(go.Scatter(
                            x=r_i*np.cos(th), y=r_i*np.sin(th), mode="lines",
                            line=dict(color="rgba(255,255,255,0.5)", width=0.8),
                            showlegend=False,
                            hovertemplate=f"{iT:.0f} °C<extra></extra>",
                        ))
                        break

        wall_short = wall_material_name.split(" (")[0][:14]
        for ra, ad, lt in [
            ((R_o + R_wi) / 2,  45,  f"{wall_short}"),
            ((R_wi + R_ti) / 2, 135, "TBC Coating"),
            ((R_ti + R_bi) / 2, 225, "Boundary"),
            (R_bi * 0.45,       315, "Feedstock"),
        ]:
            a = np.radians(ad)
            fig_t.add_annotation(
                x=ra*np.cos(a), y=ra*np.sin(a), text=lt, showarrow=False,
                font=dict(size=9, color="white"),
                bgcolor="rgba(28,10,0,0.6)", borderpad=3,
            )

        fig_t.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(visible=False, scaleanchor="y", scaleratio=1, range=[-R_o*1.18, R_o*1.18]),
            yaxis=dict(visible=False, range=[-R_o*1.18, R_o*1.18]),
            height=520,
            legend=dict(orientation="h", y=-0.06, font=dict(size=9)),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_t, use_container_width=True)

    # ── Temperature-drop explainer box ────────────────────
    st.markdown(f"""
    <div class="explain-box">
    <b>Temperature drop across each layer:</b><br>
    🔥 <b>Wall ({wall_short})</b>: {dT_wall:.1f} °C drop &nbsp;(k = {wm['k']} W/m·K)<br>
    🛡️ <b>TBC Coating</b>: {dT_tbc:.1f} °C drop &nbsp;(k = {k_tbc_c} W/m·K)<br>
    💧 <b>Boundary Layer</b>: {dT_bnd:.1f} °C drop &nbsp;(k = 0.6 W/m·K)<br>
    🌿 <b>Feedstock Core</b>: {dT_feed:.1f} °C drop &nbsp;(k = {k_feed_c:.2f} W/m·K)<br>
    <b>Total: {dT_total:.1f} °C</b> across all layers
    &nbsp;·&nbsp; Jacket: {T_jacket} °C → Core: {T_core} °C
    </div>
    """, unsafe_allow_html=True)

    # ── Radial temperature profile ─────────────────────────
    if show_prof:
        sec("Temperature Drop Across Each Layer — Wall to Core")

        rp = np.linspace(0, R_o, 800)
        Tp = Tv(rp)

        fig_p = go.Figure()

        zone_specs = [
            (R_wi, R_o,  "rgba(120,53,15,0.13)",  f"{wall_short} wall  (k = {k_wall_used} W/m·K)"),
            (R_ti, R_wi, "rgba(29,111,164,0.18)",  f"TBC coating  (k = {k_tbc_c} W/m·K)"),
            (R_bi, R_ti, "rgba(22,163,74,0.13)",   "Boundary layer  (k = 0.6 W/m·K)"),
            (0,    R_bi, "rgba(180,90,10,0.09)",   f"Feedstock  (k = {k_feed_c:.2f} W/m·K)"),
        ]
        for r0, r1, fc, zn in zone_specs:
            mask = (rp >= r0) & (rp <= r1)
            if mask.any():
                fig_p.add_trace(go.Scatter(
                    x=np.concatenate([rp[mask], rp[mask][::-1]]),
                    y=np.concatenate([Tp[mask], np.full(mask.sum(), T_core - 5)]),
                    fill="toself", fillcolor=fc,
                    line=dict(color="rgba(0,0,0,0)"),
                    name=zn, showlegend=True, hoverinfo="skip",
                ))

        # Main temperature curve
        fig_p.add_trace(go.Scatter(
            x=rp, y=Tp, mode="lines",
            line=dict(color="#78350f", width=3),
            name="Temperature profile",
            hovertemplate="r = %{x:.1f} mm | T = %{y:.1f} °C<extra></extra>",
        ))

        # Interface marker points — use the consistent calculated values
        iface_points = [
            (0,      float(T_core),     f"Core: {T_core:.0f} °C"),
            (R_bi,   float(T_bi_calc),  f"Feed edge: {T_bi_calc:.0f} °C"),
            (R_ti,   float(T_ti_calc),  f"Coating inner: {T_ti_calc:.0f} °C"),
            (R_wi,   float(T_wi_calc),  f"Wall inner: {T_wi_calc:.0f} °C"),
            (R_o,    float(T_jacket),   f"Jacket: {T_jacket} °C"),
        ]
        for rx, Tx, lt in iface_points:
            fig_p.add_trace(go.Scatter(
                x=[rx], y=[Tx], mode="markers+text",
                marker=dict(size=10, color="#78350f", line=dict(color="white", width=2)),
                text=[lt], textposition="top right",
                textfont=dict(size=8.5, color="#3d1f00"),
                showlegend=False,
            ))

        # Vertical dashed boundary lines with labels
        for rx, lbl, col in [
            (R_wi, f"Wall/TBC\n{T_wi_calc:.0f} °C",    "#92400e"),
            (R_ti, f"TBC/Bnd\n{T_ti_calc:.0f} °C",     "#1d4ed8"),
            (R_bi, f"Bnd/Feed\n{T_bi_calc:.0f} °C",    "#065f46"),
        ]:
            fig_p.add_vline(x=rx, line_dash="dot", line_color=col, line_width=1.4,
                            annotation_text=lbl, annotation_position="bottom right",
                            annotation_font_size=8, annotation_font_color=col)

        fig_p.update_layout(
            paper_bgcolor="white", plot_bgcolor="#faf7f4",
            xaxis=dict(title="Distance from reactor centre (mm)", gridcolor="#e8ddd0", range=[-2, R_o + 5]),
            yaxis=dict(title="Temperature (°C)", gridcolor="#e8ddd0",
                       range=[T_core - 15, T_jacket + 10]),
            height=380,
            legend=dict(orientation="h", y=-0.32, font=dict(size=9)),
            font=dict(family="DM Sans"),
            margin=dict(l=65, r=20, t=15, b=80),
        )
        st.plotly_chart(fig_p, use_container_width=True)

    # ── Layer summary cards ────────────────────────────────
    sec("Layer-by-Layer Summary")

    tbc_sf2 = (REACTOR_MATERIALS[tb_material]["sigma_y"] * 1e6) / max(
        REACTOR_MATERIALS[tb_material]["E"] * 1e9 *
        abs(REACTOR_MATERIALS[tb_material]["CTE"] - substrate_CTE) * 1e-6 *
        (T_jacket - T_core), 1.0)
    sf_ok      = tbc_sf2 >= 1.5
    wall_sf_ok = wall_SF  >= 1.5

    c1, c2, c3, c4, c5 = st.columns(5)
    layer_data = [
        (c1, "Heating Jacket",             f"{T_jacket} °C",              "#7c1d1d", "Heat source — constant"),
        (c2, f"{wall_short[:12]}\n(Wall)", f"−{dT_wall:.0f} °C drop",     "#92400e",
             f"{T_jacket} °C → {T_wi_calc:.0f} °C\nk = {wm['k']} W/m·K"),
        (c3, "TBC Coating",                f"−{dT_tbc:.0f} °C drop",      "#1e40af",
             f"{T_wi_calc:.0f} °C → {T_ti_calc:.0f} °C\nInsulation layer"),
        (c4, "Boundary Layer",             f"−{dT_bnd:.0f} °C drop",      "#065f46",
             f"{T_ti_calc:.0f} °C → {T_bi_calc:.0f} °C\nFluid boundary"),
        (c5, "Feedstock Core",             f"{T_core} °C",                 "#1e3a5f", "HTC reaction zone"),
    ]
    for col, zone, val, cc2, note in layer_data:
        with col:
            st.markdown(f"""<div class="layer-card">
            <div style="font-size:0.85rem;font-weight:700;color:#1c0a00;margin-bottom:4px;white-space:pre-line;">{zone}</div>
            <div style="font-size:1.4rem;font-weight:700;color:{cc2};font-family:'JetBrains Mono',monospace;">{val}</div>
            <div style="font-size:0.70rem;color:#78716c;margin-top:5px;white-space:pre-line;">{note}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    card(
        f"<b>Wall verdict — {wall_material_name.split('(')[0].strip()}:</b> "
        f"Drops <b>{dT_wall:.0f} °C</b> (k = {wm['k']} W/m·K). "
        f"Wall safety factor <b>{wall_SF:.2f}</b> "
        f"{'✅ structurally safe.' if wall_sf_ok else '⚠️ below 1.5, consider a stronger alloy or thicker wall.'} "
        f"Corrosion resistance: <b>{corr_rating}</b>.<br><br>"
        f"<b>TBC verdict — {tb_material.split('(')[0].strip()} ({tbc_t_vis} mm):</b> "
        f"Drops <b>{dT_tbc:.0f} °C</b>. "
        f"Coating safety factor <b>{tbc_sf2:.2f}</b> "
        f"{'✅ safe.' if sf_ok else '⚠️ below 1.5, cracking risk under thermal stress.'} "
        f"{'⚠️ Dry feedstock raises wall temperature — low-k coating is especially important.' if moisture_frac < 0.15 else 'Moderate moisture keeps thermal stress manageable.'}"
    )

st.markdown('<div style="text-align:center;color:#94a3b8;font-size:0.76rem;padding:18px 0 6px;">AD-HTC Fuel-Enhanced Gas Cycle · Course Project App · Adjust sidebar sliders to update all results</div>', unsafe_allow_html=True)