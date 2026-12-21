import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from tline_engine import (
    SUBSTRATE_PRESETS,
    STRUCTURE_INFO,
    design_transmission_line,
    simulate_tline_sparameters,
    draw_structure_geometry,
)
from cad_export import generate_dxf, generate_hfss_script

st.set_page_config(page_title="Linhas de Transmissão e Transições em Micro-ondas", layout="wide")
st.title("Projeto de Linhas de Transmissão, Guias de Onda e Transições")
st.caption("Planares (Microfita, Stripline, CPW, CBCPW, Slotline), Coaxial, Guias Retangular/Circular, SIW e Transição Taper Microfita-SIW")

if "tl_er" not in st.session_state:
    st.session_state["tl_er"] = 3.55
if "tl_h" not in st.session_state:
    st.session_state["tl_h"] = 0.813
if "tl_tand" not in st.session_state:
    st.session_state["tl_tand"] = 0.0027


def apply_preset():
    sel = st.session_state["tl_preset"]
    if sel != "Personalizado":
        st.session_state["tl_er"] = float(SUBSTRATE_PRESETS[sel]["er"])
        st.session_state["tl_h"] = float(SUBSTRATE_PRESETS[sel]["h_mm"])
        st.session_state["tl_tand"] = float(SUBSTRATE_PRESETS[sel]["tand"])


with st.sidebar:
    st.header("1. Estrutura e Modo")
    structure = st.selectbox("Selecione a Estrutura", list(STRUCTURE_INFO.keys()))
    design_mode = st.radio(
        "Modo de Projeto",
        ["Síntese (Calcular Dimensões)", "Análise (Informar Dimensões)"],
    )
    is_synth = design_mode.startswith("Síntese")

    st.divider()
    st.header("2. Operação e Substrato")
    f0_ghz = st.number_input("Frequência de Operação f0 (GHz)", 0.1, 300.0, 10.0, step=0.5, format="%.3f")
    f0_hz = f0_ghz * 1e9

    st.selectbox("Preset de Substrato / Dielétrico", list(SUBSTRATE_PRESETS.keys()), index=1, key="tl_preset", on_change=apply_preset)
    er = st.number_input("Constante Dielétrica (εr)", 1.0, 50.0, step=0.05, format="%.3f", key="tl_er")
    h_mm = st.number_input("Altura do Substrato h (mm)", 0.05, 20.0, step=0.05, format="%.3f", key="tl_h")
    tand = st.number_input("Tangente de Perdas (tan δ)", 0.0, 0.1, step=0.0005, format="%.4f", key="tl_tand")

    st.divider()
    if is_synth:
        st.header("3. Síntese (Impedância e Fase)")
        phase_deg_target = st.number_input(
            "Fase Elétrica Desejada θ (°)",
            min_value=1.0,
            max_value=3600.0,
            value=90.0,
            step=15.0,
            format="%.2f",
            help="Ex.: 90° = λg/4 | 180° = λg/2 | 360° = λg. O comprimento físico L será calculado automaticamente.",
        )
        length_mm = 30.0
    else:
        st.header("3. Análise (Largura e Comprimento)")
        phase_deg_target = None
        lbl_len = "Comprimento do Corpo SIW L (mm)" if structure == "Transição Taper Microfita-SIW" else "Comprimento Físico da Linha L (mm)"
        length_mm = st.number_input(lbl_len, 0.1, 500.0, 15.0, step=1.0, format="%.3f")

    z0_target = 50.0
    if structure not in ("Guia de Onda Retangular", "Guia de Onda Circular", "SIW (Substrate Integrated Waveguide)"):
        z_lbl = "Impedância Alvo Z0 (Ω)" if is_synth else "Impedância de Referência das Portas Z_ref (Ω)"
        z0_target = st.number_input(z_lbl, 10.0, 250.0, 50.0, step=5.0)

    # Parâmetros transversais conforme a estrutura e o modo
    w_mm_in, s_mm_in = 1.8, 0.3
    coax_b_mm_in, coax_a_mm_in = 3.5, 1.0
    wg_a_mm_in, wg_b_mm_in = 22.86, 10.16
    circ_r_mm_in = 12.0
    siw_d_mm_in, siw_p_mm_in, siw_a_mm_in = 0.8, 1.5, 12.0
    taper_lam_mult, feed_len_mm = 0.50, 5.0

    if structure in ("CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)"):
        s_mm_in = st.number_input("Largura da Fenda / Gap S (mm)", 0.05, 5.0, 0.30, step=0.05, format="%.3f")
        if not is_synth:
            w_mm_in = st.number_input("Largura do Condutor Central W (mm)", 0.05, 20.0, 1.80, step=0.1, format="%.3f")
    elif structure in ("Microfita (Microstrip)", "Stripline", "Slotline") and not is_synth:
        w_lbl = "Largura da Fenda W (mm)" if structure == "Slotline" else "Largura da Trilha W (mm)"
        w_mm_in = st.number_input(w_lbl, 0.05, 30.0, 1.80, step=0.1, format="%.3f")
    elif structure == "Cabo Coaxial":
        coax_b_mm_in = st.number_input("Raio Externo do Dielétrico b (mm)", 0.3, 30.0, 3.5, step=0.1, format="%.3f")
        if not is_synth:
            coax_a_mm_in = st.number_input("Raio do Condutor Interno a (mm)", 0.05, coax_b_mm_in * 0.9, 1.0, step=0.05, format="%.3f")
    elif structure == "Guia de Onda Retangular" and not is_synth:
        wg_a_mm_in = st.number_input("Dimensão Maior a (mm)", 1.0, 200.0, 22.86, step=0.5, format="%.2f")
        wg_b_mm_in = st.number_input("Dimensão Menor b (mm)", 0.5, 100.0, 10.16, step=0.5, format="%.2f")
    elif structure == "Guia de Onda Circular" and not is_synth:
        circ_r_mm_in = st.number_input("Raio Interno a (mm)", 1.0, 100.0, 11.0, step=0.5, format="%.2f")
    elif structure in ("SIW (Substrate Integrated Waveguide)", "Transição Taper Microfita-SIW"):
        siw_d_mm_in = st.number_input("Diâmetro da Via d (mm)", 0.1, 5.0, 0.8, step=0.1, format="%.2f")
        siw_p_mm_in = st.number_input("Passo entre Vias p (mm)", 0.2, 10.0, 1.5, step=0.1, format="%.2f")
        if structure == "Transição Taper Microfita-SIW":
            taper_lam_mult = st.slider("Comprimento do Taper Lt (× λg)", 0.25, 1.0, 0.50, step=0.05)
            feed_len_mm = st.number_input("Comp. Alimentação Microfita (mm)", 1.0, 30.0, 5.0, step=1.0)
        if not is_synth:
            siw_a_mm_in = st.number_input("Largura SIW a_SIW (mm)", 2.0, 100.0, 12.0, step=0.5, format="%.2f")

res = design_transmission_line(
    structure=structure,
    f0_hz=f0_hz,
    er=er,
    h_mm=h_mm,
    z0_target=z0_target,
    length_mm=length_mm,
    phase_deg_target=phase_deg_target,
    tand=tand,
    design_mode=design_mode,
    w_mm_in=w_mm_in,
    s_mm_in=s_mm_in,
    coax_b_mm_in=coax_b_mm_in,
    coax_a_mm_in=coax_a_mm_in,
    wg_a_mm_in=wg_a_mm_in,
    wg_b_mm_in=wg_b_mm_in,
    circ_r_mm_in=circ_r_mm_in,
    siw_d_mm_in=siw_d_mm_in,
    siw_p_mm_in=siw_p_mm_in,
    siw_a_mm_in=siw_a_mm_in,
    taper_lam_mult=taper_lam_mult,
    feed_len_mm=feed_len_mm,
)

st.info(f"**Sobre a estrutura — {structure}:**\n\n{STRUCTURE_INFO[structure]['comment']}")
for w_msg in res["warnings"]:
    st.warning(w_msg)

# 1. Métricas Principais
c1, c2, c3, c4 = st.columns(4)
if structure == "Transição Taper Microfita-SIW":
    z_label = "Impedância SIW (Z_PI)"
elif res["is_waveguide"]:
    z_label = "Impedância de Onda Z_TE"
else:
    z_label = "Nova Impedância Z0" if not is_synth else "Impedância Característica Z0"

z_str = f"{res['z0_calc']:.2f} Ω" if not np.isnan(res["z0_calc"]) else "Evanescente"
c1.metric(z_label, z_str, f"ε_eff = {res['er_eff']:.3f}")

lam_str = f"{res['lam_g_mm']:.3f} mm" if not np.isnan(res["lam_g_mm"]) else "—"
c2.metric("Comprimento de Onda Guiado (λg)", lam_str, f"em f0 = {f0_ghz:.2f} GHz")

phase_str = f"{res['phase_deg']:.2f}°" if not np.isnan(res["phase_deg"]) else "—"
len_delta = f"L = {res['length_mm']:.3f} mm"
c3.metric("Fase Elétrica (θ)" if not is_synth else "Comprimento p/ Fase θ", f"{res['length_mm']:.3f} mm" if is_synth else phase_str, f"θ = {phase_str}" if is_synth else len_delta)

c4.metric("Largura de Banda Monomodo", f"{res['bw_hz']/1e9:.2f} GHz", f"{res['f_min_hz']/1e9:.2f} – {res['f_max_hz']/1e9:.2f} GHz")

# 2. Painel Dedicado: Calculadora de Fase (Síntese) ou Resumo de Análise
st.divider()
if is_synth:
    st.subheader("Calculadora de Dimensão em Função da Fase (Síntese)")
    if not np.isnan(res["lam_g_mm"]):
        lam_g = res["lam_g_mm"]
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        col_p1.metric("Fase Escolhida (θ)", f"{res['phase_deg']:.2f}°", f"{res['phase_rad']:.3f} rad")
        col_p2.metric("Comprimento Físico (L)", f"{res['length_mm']:.4f} mm", f"{res['length_mm']/lam_g:.3f} λg")
        col_p3.metric("Linha de λg/4 (90°)", f"{lam_g/4.0:.4f} mm", "Transformador / Stub")
        col_p4.metric("Linha de λg/2 (180°)", f"{lam_g/2.0:.4f} mm", "Ressonador")
    else:
        st.warning("Não é possível calcular L a partir da fase porque f0 está abaixo da frequência de corte.")
else:
    st.subheader("Resultado da Análise (Nova Impedância e Fase)")
    if not np.isnan(res["lam_g_mm"]):
        lam_g = res["lam_g_mm"]
        col_a1, col_a2, col_a3, col_a4 = st.columns(4)
        col_a1.metric("Nova Impedância Calculada", z_str, f"ε_eff = {res['er_eff']:.4f}")
        col_a2.metric("Fase Elétrica Resultante (θ)", f"{res['phase_deg']:.2f}°", f"{res['phase_rad']:.4f} rad")
        col_a3.metric("Comprimento Elétrico (L/λg)", f"{res['length_mm']/lam_g:.4f} λg", f"L = {res['length_mm']:.3f} mm")
        col_a4.metric("Comprimento de Onda Guiado (λg)", f"{lam_g:.4f} mm", f"f0 = {f0_ghz:.3f} GHz")
    else:
        st.warning("Onda evanescente em f0 — ajuste as dimensões transversais ou aumente f0 acima da frequência de corte.")

st.divider()

# 3. Geometria 2D e Dimensões Físicas
col_g, col_d = st.columns([1.4, 1.0])
with col_g:
    st.subheader("Geometria em Escala (mm)")
    fig_geo = draw_structure_geometry(res)
    st.pyplot(fig_geo, use_container_width=True)
    plt.close(fig_geo)

with col_d:
    st.subheader("Dimensões Físicas")
    df_dims = pd.DataFrame([
        {"Parâmetro": k, "Valor": f"{v:.4f}" if not np.isnan(v) else "—"}
        for k, v in res["dims"].items()
    ])
    st.dataframe(df_dims, use_container_width=True, hide_index=True)

    if res["modes"]:
        st.subheader("Modos de Operação (Dominante e Superiores)")
        df_modes = pd.DataFrame([
            {
                "Ordem": "Dominante" if i == 0 else f"{i+1}º Modo",
                "Modo": m["Modo"],
                "fc (GHz)": m["fc_hz"] / 1e9,
                "Status em f0": "Propagante" if f0_hz > m["fc_hz"] else "Cortado (Evanescente)",
            }
            for i, m in enumerate(res["modes"])
        ])
        st.dataframe(df_modes.style.format({"fc (GHz)": "{:.3f}"}), use_container_width=True, hide_index=True)

st.divider()

# 4. Resposta em Frequência (S21 e S11)
st.subheader("Resposta em Frequência — Parâmetros S21 e S11")
if res["is_waveguide"]:
    fc1_ghz = res["modes"][0]["fc_hz"] / 1e9
    f_start_def = max(0.5 * fc1_ghz, 0.1)
    f_stop_def = max(res["modes"][1]["fc_hz"] / 1e9 * 1.25, f0_ghz * 1.5)
else:
    f_start_def = max(0.1, f0_ghz * 0.1)
    f_stop_def = max(f0_ghz * 2.0, min(res["f_max_hz"] / 1e9 * 1.1, f0_ghz * 3.0))

col_f1, col_f2, col_f3 = st.columns(3)
f_start_ghz = col_f1.number_input("Início da Varredura (GHz)", 0.05, 290.0, float(round(f_start_def, 2)), step=0.5)
f_stop_ghz = col_f2.number_input("Fim da Varredura (GHz)", f_start_ghz + 0.1, 300.0, float(round(f_stop_def, 2)), step=0.5)
default_zref = float(z0_target) if (not res["is_waveguide"] or structure == "Transição Taper Microfita-SIW") else (
    float(round(res["z0_calc"], 1)) if not np.isnan(res["z0_calc"]) else 377.0
)
z_ref_in = col_f3.number_input("Impedância das Portas Z_ref (Ω)", 1.0, 1000.0, default_zref, step=5.0)

freqs_hz = np.linspace(f_start_ghz * 1e9, f_stop_ghz * 1e9, 1000)
s21_db, s11_db, alpha_db_m = simulate_tline_sparameters(res, freqs_hz, z_ref=z_ref_in)

tab_sp, tab_att = st.tabs(["Parâmetros S (|S21| e |S11|)", "Atenuação α (dB/m)"])
with tab_sp:
    fig_s, ax_s = plt.subplots(figsize=(10, 4.4))
    ax_s.plot(freqs_hz / 1e9, s21_db, lw=2.2, color="#2563EB", label="|S21| Transmissão (dB)")
    ax_s.plot(freqs_hz / 1e9, s11_db, lw=1.6, ls="--", color="#DC2626", label="|S11| Reflexão (dB)")

    b_lo, b_hi = max(res["f_min_hz"] / 1e9, f_start_ghz), min(res["f_max_hz"] / 1e9, f_stop_ghz)
    if b_hi > b_lo:
        ax_s.axvspan(b_lo, b_hi, color="#22C55E", alpha=0.10, label="Banda Monomodo Útil")

    ax_s.axvline(f0_ghz, color="black", ls=":", lw=1.3, label=f"f0 = {f0_ghz:.2f} GHz")
    for m in res["modes"][:4]:
        fm_ghz = m["fc_hz"] / 1e9
        if f_start_ghz < fm_ghz < f_stop_ghz:
            ax_s.axvline(fm_ghz, color="purple", ls="-.", lw=1.0, alpha=0.75)
            ax_s.text(fm_ghz, -3.5, f" {m['Modo']}\n {fm_ghz:.2f} GHz", color="purple", fontsize=8, fontweight="bold", va="top")

    ax_s.set_xlabel("Frequência (GHz)")
    ax_s.set_ylabel("Magnitude (dB)")
    ax_s.set_ylim(-50, 2)
    ax_s.grid(True, ls=":", alpha=0.6)
    ax_s.legend(loc="lower right", fontsize=8.5)
    st.pyplot(fig_s, use_container_width=True)
    plt.close(fig_s)

with tab_att:
    fig_a, ax_a = plt.subplots(figsize=(10, 4.0))
    ax_a.plot(freqs_hz / 1e9, alpha_db_m, lw=2.0, color="#D97706", label="Atenuação Total α (dB/m)")
    ax_a.axvline(f0_ghz, color="black", ls=":", lw=1.2, label=f"f0 = {f0_ghz:.2f} GHz")
    ax_a.set_xlabel("Frequência (GHz)")
    ax_a.set_ylabel("Atenuação (dB/m)")
    ax_a.set_ylim(0, min(float(np.percentile(alpha_db_m, 95)) * 1.4 + 1.0, 200.0))
    ax_a.grid(True, ls=":", alpha=0.6)
    ax_a.legend()
    st.pyplot(fig_a, use_container_width=True)
    plt.close(fig_a)

st.divider()

# 5. Exportação Ansys HFSS e DXF
st.subheader("Exportação CAD e Simulação Eletromagnética")
slug = structure.split("(")[0].strip().lower().replace(" ", "_").replace("ç", "c").replace("ã", "a")

col_e1, col_e2 = st.columns(2)
with col_e1:
    st.download_button(
        label="Baixar Script 3D — Ansys HFSS (.py)",
        data=generate_hfss_script(res, f_start_ghz, f_stop_ghz),
        file_name=f"hfss_{slug}_{f0_ghz:.1f}GHz.py",
        mime="text/x-python",
        use_container_width=True,
    )
    st.caption("No Ansys Electronics Desktop: **Tools → Run Script...**")

with col_e2:
    st.download_button(
        label="Baixar Desenho Técnico 2D — DXF (.dxf)",
        data=generate_dxf(res),
        file_name=f"layout_{slug}_{f0_ghz:.1f}GHz.dxf",
        mime="application/dxf",
        use_container_width=True,
    )
    st.caption("Formato DXF R12 em milímetros (compatível com HFSS, CST, ADS, KiCad e AutoCAD).")

st.divider()

# 6. Equações Utilizadas
st.subheader(f"Equações Utilizadas — {structure}")

if structure == "Microfita (Microstrip)":
    st.latex(r"\varepsilon_{\text{eff}} = \frac{\varepsilon_r + 1}{2} + \frac{\varepsilon_r - 1}{2}\left(1 + 12\frac{h}{W}\right)^{-1/2}, \qquad \lambda_g = \frac{c}{f_0\sqrt{\varepsilon_{\text{eff}}}}")
    st.latex(r"Z_0 = \begin{cases} \dfrac{60}{\sqrt{\varepsilon_{\text{eff}}}}\ln\!\left(\dfrac{8h}{W} + \dfrac{W}{4h}\right), & W/h \le 1 \\[10pt] \dfrac{120\pi}{\sqrt{\varepsilon_{\text{eff}}}\left[\dfrac{W}{h} + 1.393 + 0.667\ln\!\left(\dfrac{W}{h} + 1.444\right)\right]}, & W/h > 1 \end{cases}")

elif structure == "Stripline":
    st.latex(r"b = 2h, \qquad \varepsilon_{\text{eff}} = \varepsilon_r, \qquad Z_0 = \frac{30\pi}{\sqrt{\varepsilon_r}\left(\dfrac{W_e}{b} + 0.441\right)}")

elif structure == "CPW (Coplanar Waveguide)":
    st.latex(r"k_0 = \frac{W}{W + 2S}, \qquad k_1 = \frac{\sinh\!\left(\frac{\pi W}{4h}\right)}{\sinh\!\left(\frac{\pi(W + 2S)}{4h}\right)}, \qquad k'_i = \sqrt{1 - k_i^2}")
    st.latex(r"\varepsilon_{\text{eff}} = 1 + \frac{\varepsilon_r - 1}{2}\frac{K(k_1)}{K(k'_1)}\frac{K(k'_0)}{K(k_0)}, \qquad Z_0 = \frac{30\pi}{\sqrt{\varepsilon_{\text{eff}}}}\frac{K(k'_0)}{K(k_0)}")

elif structure == "CBCPW (Conductor-Backed CPW)":
    st.latex(r"k_0 = \frac{W}{W + 2S}, \qquad k_3 = \frac{\tanh\!\left(\frac{\pi W}{4h}\right)}{\tanh\!\left(\frac{\pi(W + 2S)}{4h}\right)}, \qquad k'_i = \sqrt{1 - k_i^2}")
    st.latex(r"\varepsilon_{\text{eff}} = \frac{1 + \varepsilon_r \dfrac{K(k'_0)}{K(k_0)}\dfrac{K(k_3)}{K(k'_3)}}{1 + \dfrac{K(k'_0)}{K(k_0)}\dfrac{K(k_3)}{K(k'_3)}}, \qquad Z_0 = \frac{60\pi}{\sqrt{\varepsilon_{\text{eff}}}}\cdot\frac{1}{\dfrac{K(k_0)}{K(k'_0)} + \dfrac{K(k_3)}{K(k'_3)}}")

elif structure == "Slotline":
    st.latex(r"\varepsilon_{\text{eff}} = \left(\frac{\lambda_0}{\lambda_g}\right)^2, \qquad Z_0 = f\!\left(\frac{W}{h}, \frac{h}{\lambda_0}, \varepsilon_r\right) \;\text{(Janaswamy--Schaubert / Garg)}")

elif structure == "Cabo Coaxial":
    st.latex(r"Z_0 = \frac{60}{\sqrt{\varepsilon_r}}\ln\!\left(\frac{b}{a}\right), \qquad f_{c,\text{TE}_{11}} \approx \frac{c}{\pi\sqrt{\varepsilon_r}(a + b)}")

elif structure == "Guia de Onda Retangular":
    st.latex(r"f_{c,mn} = \frac{c}{2\sqrt{\varepsilon_r}}\sqrt{\left(\frac{m}{a}\right)^2 + \left(\frac{n}{b}\right)^2}, \qquad Z_{\text{TE}_{10}}(f) = \frac{\eta_0 / \sqrt{\varepsilon_r}}{\sqrt{1 - (f_{c,10}/f)^2}}")

elif structure == "Guia de Onda Circular":
    st.latex(r"f_{c,nm}^{\text{TE}} = \frac{c\,p'_{nm}}{2\pi a\sqrt{\varepsilon_r}}, \qquad f_{c,nm}^{\text{TM}} = \frac{c\,p_{nm}}{2\pi a\sqrt{\varepsilon_r}}, \qquad Z_{\text{TE}_{11}}(f) = \frac{\eta_0 / \sqrt{\varepsilon_r}}{\sqrt{1 - (f_{c,\text{TE}_{11}}/f)^2}}")

elif structure == "SIW (Substrate Integrated Waveguide)":
    st.latex(r"a_{\text{eff}} = a_{\text{SIW}} - 1.08\frac{d^2}{p} + 0.1\frac{d^2}{a_{\text{SIW}}}, \qquad f_{c,\text{TE}_{m0}} = \frac{m\,c}{2\,a_{\text{eff}}\sqrt{\varepsilon_r}}")

else:
    st.latex(r"a_{\text{eff}} = a_{\text{SIW}} - 1.08\frac{d^2}{p} + 0.1\frac{d^2}{a_{\text{SIW}}}, \qquad Z_{\text{SIW,PI}}(f_0) = \frac{\pi^2}{8}\frac{h}{a_{\text{eff}}}\frac{\eta_0 / \sqrt{\varepsilon_r}}{\sqrt{1 - (f_{c,10}/f_0)^2}}")
    st.latex(r"Z_{\text{microfita}}(W_t) = Z_{\text{SIW,PI}}(f_0), \qquad L_t = m \cdot \lambda_{g,\text{taper}} \quad (0.25 \le m \le 1.0)")

st.markdown(r"**Relação entre Comprimento Físico ($L$), Comprimento de Onda Guiado ($\lambda_g$) e Fase Elétrica ($\theta$)**")
st.latex(r"L = \frac{\theta^\circ}{360^\circ}\,\lambda_g \quad (\text{Síntese}), \qquad \theta^\circ = 360^\circ\,\frac{L}{\lambda_g} \quad (\text{Análise})")

st.markdown(r"**Parâmetros $S$ via Matriz ABCD em Cascata ($\gamma = \alpha + j\beta$)**")
st.latex(
    r"\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \prod_{k} \begin{bmatrix} \cosh(\gamma_k l_k) & Z_{c,k}\sinh(\gamma_k l_k) \\ \frac{1}{Z_{c,k}}\sinh(\gamma_k l_k) & \cosh(\gamma_k l_k) \end{bmatrix}, \qquad "
    r"S_{21} = \frac{2}{A + \frac{B}{Z_{\text{ref}}} + C Z_{\text{ref}} + D}, \qquad "
    r"S_{11} = \frac{A + \frac{B}{Z_{\text{ref}}} - C Z_{\text{ref}} - D}{A + \frac{B}{Z_{\text{ref}}} + C Z_{\text{ref}} + D}"
)
