import numpy as np
from scipy import optimize, special
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

C0 = 299792458.0          # Velocidade da luz no vácuo (m/s)
MU0 = 4.0 * np.pi * 1e-7  # Permeabilidade do vácuo (H/m)
ETA0 = 120.0 * np.pi      # Impedância intrínseca do espaço livre (Ω)

SUBSTRATE_PRESETS = {
    "FR-4 (εr = 4.4, h = 1.6 mm, tanδ = 0.020)": {"er": 4.4, "h_mm": 1.6, "tand": 0.020},
    "Rogers RO4003C (εr = 3.55, h = 0.813 mm, tanδ = 0.0027)": {"er": 3.55, "h_mm": 0.813, "tand": 0.0027},
    "Rogers RO4350B (εr = 3.66, h = 0.762 mm, tanδ = 0.0037)": {"er": 3.66, "h_mm": 0.762, "tand": 0.0037},
    "Rogers RT/duroid 5880 (εr = 2.2, h = 0.787 mm, tanδ = 0.0009)": {"er": 2.2, "h_mm": 0.787, "tand": 0.0009},
    "Alumina 99.5% (εr = 9.8, h = 0.635 mm, tanδ = 0.0002)": {"er": 9.8, "h_mm": 0.635, "tand": 0.0002},
    "Ar / Vácuo (εr = 1.0, tanδ = 0.0)": {"er": 1.0, "h_mm": 1.6, "tand": 0.0},
    "Personalizado": {"er": 3.55, "h_mm": 0.813, "tand": 0.0027},
}

STRUCTURE_INFO = {
    "Microfita (Microstrip)": {
        "category": "Planar",
        "comment": (
            "Consiste em uma trilha condutora sobre um substrato dielétrico com plano de terra na face oposta. "
            "Propaga modo quase-TEM devido à interface ar-dielétrico. É a linha planar mais utilizada em circuitos "
            "integrados de micro-ondas (MIC/MMIC), filtros, divisores e antenas patch pela facilidade de fabricação."
        ),
    },
    "Stripline": {
        "category": "Planar",
        "comment": (
            "Trilha condutora centralizada entre dois planos de terra paralelos, totalmente imersa em dielétrico "
            "homogêneo de espessura total b = 2h. Suporta modo TEM puro e oferece excelente blindagem contra "
            "radiação espúria e diafonia em placas multicamadas."
        ),
    },
    "CPW (Coplanar Waveguide)": {
        "category": "Planar",
        "comment": (
            "O condutor central de largura W e os dois planos de terra laterais (separados por fendas S) ficam na "
            "mesma face do substrato. Permite conectar componentes série e shunt diretamente ao terra sem vias "
            "metalizadas, reduzindo indutâncias parasitas em altas frequências."
        ),
    },
    "CBCPW (Conductor-Backed CPW)": {
        "category": "Planar",
        "comment": (
            "Também chamada de GCPW (Grounded CPW), adiciona um plano de terra contínuo na face inferior do substrato "
            "ao CPW convencional. Melhora a rigidez mecânica, a dissipação térmica e a blindagem, além de facilitar "
            "a integração com microfita e conectores coaxiais."
        ),
    },
    "Slotline": {
        "category": "Planar",
        "comment": (
            "Formada por uma fenda estreita de largura W aberta em um plano metálico sobre uma única face do "
            "substrato dielétrico. Propaga modo não-TEM (quase-TE) com campo elétrico transversal na fenda, "
            "sendo muito usada em baluns, transições e antenas Vivaldi."
        ),
    },
    "Cabo Coaxial": {
        "category": "Coaxial",
        "comment": (
            "Dois condutores cilíndricos concêntricos (raio interno a e raio externo b) separados por dielétrico. "
            "Propaga modo TEM puro de DC até o corte do primeiro modo superior (TE11), garantindo blindagem total "
            "e ampla largura de banda."
        ),
    },
    "Guia de Onda Retangular": {
        "category": "Guia de Onda",
        "comment": (
            "Tubo metálico oco (ou preenchido por dielétrico) de seção retangular a × b (comumente a = 2b). "
            "Opera acima do corte do modo dominante TE10, oferecendo altíssima capacidade de potência e baixas perdas."
        ),
    },
    "Guia de Onda Circular": {
        "category": "Guia de Onda",
        "comment": (
            "Guia cilíndrico de raio interno a cujo modo dominante é o TE11. Muito utilizado em alimentadores "
            "de antenas parabólicas, juntas rotativas de radar e sistemas com polarização circular."
        ),
    },
    "SIW (Substrate Integrated Waveguide)": {
        "category": "Guia de Onda",
        "comment": (
            "Sintetiza um guia de onda retangular em substrato planar (PCB) com duas fileiras de vias metalizadas "
            "conectando os planos superior e inferior. Combina alto fator Q e blindagem com baixo custo de fabricação."
        ),
    },
    "Transição Taper Microfita-SIW": {
        "category": "Transição",
        "comment": (
            "Realiza o casamento de impedância e a conversão modal entre o modo quase-TEM da linha de microfita "
            "(50 Ω) e o modo TE10 do SIW usando uma seção trapezoidal (taper linear). A largura final W_t casa a "
            "impedância da microfita à impedância potência-corrente (Z_PI) do SIW."
        ),
    },
}


# =============================================================================
# 1. FUNÇÕES AUXILIARES DE SÍNTESE / ANÁLISE
# =============================================================================
def _microstrip_analysis(w_mm: float, h_mm: float, er: float) -> tuple[float, float]:
    u = max(w_mm / h_mm, 1e-4)
    er_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / np.sqrt(1.0 + 12.0 / u)
    if u <= 1.0:
        z0 = (60.0 / np.sqrt(er_eff)) * np.log(8.0 / u + 0.25 * u)
    else:
        z0 = (120.0 * np.pi) / (np.sqrt(er_eff) * (u + 1.393 + 0.667 * np.log(u + 1.444)))
    return float(z0), float(er_eff)


def _microstrip_synthesis(z0_target: float, h_mm: float, er: float) -> float:
    z0_c = float(np.clip(z0_target, 5.0, 260.0))
    A = (z0_c / 60.0) * np.sqrt((er + 1.0) / 2.0) + ((er - 1.0) / (er + 1.0)) * (0.23 + 0.11 / er)
    B = (377.0 * np.pi) / (2.0 * z0_c * np.sqrt(er))
    exp_2a = np.exp(2.0 * A)
    wh_narrow = (8.0 * np.exp(A)) / (exp_2a - 2.0) if exp_2a > 2.0 else 10.0
    if wh_narrow < 2.0:
        wh = wh_narrow
    else:
        wh = (2.0 / np.pi) * (
            B - 1.0 - np.log(max(2.0 * B - 1.0, 1e-6))
            + ((er - 1.0) / (2.0 * er)) * (np.log(max(B - 1.0, 1e-6)) + 0.39 - 0.61 / er)
        )
    return float(max(wh, 1e-3) * h_mm)


def _stripline_analysis(w_mm: float, b_mm: float, er: float) -> float:
    wb = max(w_mm / b_mm, 1e-4)
    we_b = wb if wb > 0.35 else wb - (0.35 - wb) ** 2
    return float((30.0 * np.pi) / (np.sqrt(er) * (max(we_b, 1e-4) + 0.441)))


def _stripline_synthesis(z0_target: float, b_mm: float, er: float) -> float:
    x = (30.0 * np.pi) / (np.sqrt(er) * max(z0_target, 5.0)) - 0.441
    wb = x if np.sqrt(er) * z0_target < 120.0 else 0.85 - np.sqrt(max(0.6 - x, 1e-6))
    return float(max(wb, 1e-3) * b_mm)


def _cpw_analysis(w_mm: float, s_mm: float, h_mm: float, er: float) -> tuple[float, float]:
    w_mm, s_mm = max(w_mm, 1e-4), max(s_mm, 1e-4)
    k0 = np.clip(w_mm / (w_mm + 2.0 * s_mm), 1e-6, 1.0 - 1e-8)
    k0p = np.sqrt(1.0 - k0**2)
    arg1 = np.clip((np.pi * w_mm) / (4.0 * h_mm), 1e-6, 40.0)
    arg2 = np.clip((np.pi * (w_mm + 2.0 * s_mm)) / (4.0 * h_mm), 1e-6, 40.0)
    k1 = np.clip(np.sinh(arg1) / np.sinh(arg2), 1e-6, 1.0 - 1e-8)
    k1p = np.sqrt(1.0 - k1**2)
    K_k0, K_k0p = special.ellipk(k0**2), special.ellipk(k0p**2)
    K_k1, K_k1p = special.ellipk(k1**2), special.ellipk(k1p**2)
    er_eff = 1.0 + 0.5 * (er - 1.0) * (K_k1 / K_k1p) * (K_k0p / K_k0)
    z0 = (30.0 * np.pi / np.sqrt(er_eff)) * (K_k0p / K_k0)
    return float(z0), float(er_eff)


def _cbcpw_analysis(w_mm: float, s_mm: float, h_mm: float, er: float) -> tuple[float, float]:
    w_mm, s_mm = max(w_mm, 1e-4), max(s_mm, 1e-4)
    k0 = np.clip(w_mm / (w_mm + 2.0 * s_mm), 1e-6, 1.0 - 1e-8)
    k0p = np.sqrt(1.0 - k0**2)
    t1 = np.tanh((np.pi * w_mm) / (4.0 * h_mm))
    t2 = np.tanh((np.pi * (w_mm + 2.0 * s_mm)) / (4.0 * h_mm))
    k3 = np.clip(t1 / max(t2, 1e-12), 1e-6, 1.0 - 1e-10)
    k3p = np.sqrt(1.0 - k3**2)
    K_k0, K_k0p = special.ellipk(k0**2), special.ellipk(k0p**2)
    K_k3, K_k3p = special.ellipk(k3**2), special.ellipk(k3p**2)
    ratio_0 = K_k0 / K_k0p
    ratio_3 = K_k3 / K_k3p
    er_eff = (1.0 + er * (K_k0p / K_k0) * ratio_3) / (1.0 + (K_k0p / K_k0) * ratio_3)
    z0 = (60.0 * np.pi / np.sqrt(er_eff)) / (ratio_0 + ratio_3)
    return float(z0), float(er_eff)


def _slotline_analysis(w_mm: float, h_mm: float, er: float, f_hz: float) -> tuple[float, float]:
    lam0_mm = (C0 / max(f_hz, 1e6)) * 1e3
    wh = np.clip(w_mm / h_mm, 0.002, 1.0)
    h_lam0 = np.clip(h_mm / lam0_mm, 0.005, 0.25)
    if er <= 3.8:
        lam_ratio = (
            1.045 - 0.365 * np.log(max(er, 1.1))
            + (6.3 * wh * (er ** 0.945)) / (238.64 + 100.0 * wh)
            - (0.148 - 8.81 * (er + 0.95) / (100.0 * er)) * np.log(h_lam0)
        )
    else:
        lam_ratio = (
            0.9217 - 0.277 * np.log(er)
            + 0.0322 * wh * np.sqrt(er / (wh + 0.435))
            - 0.01 * np.log(h_lam0) * (4.6 - 3.65 / (er**2 * (9.06 - 100.0 * h_lam0) ** 1.5))
            if h_lam0 < 0.085
            else 0.9217 - 0.277 * np.log(er) + 0.0322 * wh * np.sqrt(er / (wh + 0.435))
        )
    lam_ratio = float(np.clip(lam_ratio, 1.0 / np.sqrt(max(er, 1.01)), 0.995))
    er_eff = 1.0 / (lam_ratio**2)
    z0 = (
        73.6 - 2.15 * er
        + (638.9 - 31.37 * er) * (wh ** 0.6)
        + (36.23 * (er ** 1.15) * wh) / (1.0 + 18.0 * wh)
        + 12.0 * np.log(h_lam0 + 0.05) * (0.25 + wh)
    )
    return float(np.clip(z0, 25.0, 250.0)), float(er_eff)


def _rect_wg_modes(a_mm: float, b_mm: float, er: float, n_modes: int = 8) -> list[dict]:
    a_m, b_m = a_mm * 1e-3, b_mm * 1e-3
    modes = []
    for m in range(0, 5):
        for n in range(0, 5):
            if m == 0 and n == 0:
                continue
            fc = (C0 / (2.0 * np.sqrt(er))) * np.sqrt((m / a_m) ** 2 + (n / b_m) ** 2)
            modes.append({"Modo": f"TE_{m}{n}", "Tipo": "TE", "m": m, "n": n, "fc_hz": float(fc)})
            if m >= 1 and n >= 1:
                modes.append({"Modo": f"TM_{m}{n}", "Tipo": "TM", "m": m, "n": n, "fc_hz": float(fc)})
    modes.sort(key=lambda item: (item["fc_hz"], item["Tipo"]))
    return modes[:n_modes]


def _circ_wg_modes(radius_mm: float, er: float, n_modes: int = 8) -> list[dict]:
    a_m = radius_mm * 1e-3
    modes = []
    for n in range(0, 5):
        te_roots = special.jnp_zeros(n, 3)
        tm_roots = special.jn_zeros(n, 3)
        for m_idx, root in enumerate(te_roots, start=1):
            fc = (C0 * root) / (2.0 * np.pi * a_m * np.sqrt(er))
            modes.append({"Modo": f"TE_{n}{m_idx}", "Tipo": "TE", "Raiz": float(root), "fc_hz": float(fc)})
        for m_idx, root in enumerate(tm_roots, start=1):
            fc = (C0 * root) / (2.0 * np.pi * a_m * np.sqrt(er))
            modes.append({"Modo": f"TM_{n}{m_idx}", "Tipo": "TM", "Raiz": float(root), "fc_hz": float(fc)})
    modes.sort(key=lambda item: item["fc_hz"])
    return modes[:n_modes]


def _siw_modes(a_eff_mm: float, er: float, n_modes: int = 5) -> list[dict]:
    a_m = a_eff_mm * 1e-3
    return [
        {"Modo": f"TE_{m}0", "Tipo": "TE", "m": m, "n": 0, "fc_hz": float((m * C0) / (2.0 * a_m * np.sqrt(er)))}
        for m in range(1, n_modes + 1)
    ]


# =============================================================================
# 2. MOTOR PRINCIPAL DE PROJETO (SÍNTESE COM FASE E ANÁLISE COM L + LARGURA)
# =============================================================================
def design_transmission_line(
    structure: str,
    f0_hz: float,
    er: float,
    h_mm: float,
    z0_target: float = 50.0,
    length_mm: float = 30.0,
    phase_deg_target: float | None = None,
    tand: float = 0.0027,
    sigma: float = 5.8e7,
    design_mode: str = "Síntese (Calcular Dimensões)",
    w_mm_in: float = 1.8,
    s_mm_in: float = 0.3,
    coax_b_mm_in: float = 3.5,
    coax_a_mm_in: float = 1.0,
    wg_a_mm_in: float = 22.86,
    wg_b_mm_in: float = 10.16,
    circ_r_mm_in: float = 12.0,
    siw_d_mm_in: float = 0.8,
    siw_p_mm_in: float = 1.5,
    siw_a_mm_in: float = 12.0,
    taper_lam_mult: float = 0.50,
    feed_len_mm: float = 5.0,
) -> dict:
    """
    Executa síntese (calcula largura/dimensões transversais e comprimento L a partir da fase)
    ou análise (recebe dimensões + comprimento L e calcula nova impedância, λg e fase).
    """
    warnings = []
    modes = []
    dims = {}
    is_synth = design_mode.startswith("Síntese")
    is_waveguide = structure in (
        "Guia de Onda Retangular",
        "Guia de Onda Circular",
        "SIW (Substrate Integrated Waveguide)",
        "Transição Taper Microfita-SIW",
    )

    def _resolve_length(lam_g_val: float) -> float:
        if is_synth and (phase_deg_target is not None) and (not np.isnan(lam_g_val)) and lam_g_val > 0:
            return float((phase_deg_target / 360.0) * lam_g_val)
        return float(length_mm)

    # --- A. MICROFITA ---
    if structure == "Microfita (Microstrip)":
        w_mm = _microstrip_synthesis(z0_target, h_mm, er) if is_synth else w_mm_in
        z0_calc, er_eff = _microstrip_analysis(w_mm, h_mm, er)
        lam_g_mm = (C0 / (f0_hz * np.sqrt(er_eff))) * 1e3
        eff_L = _resolve_length(lam_g_mm)
        f_tm0 = C0 / (4.0 * (h_mm * 1e-3) * np.sqrt(max(er - 1.0, 0.01)))
        f_te1 = C0 / (np.sqrt(er) * (2.0 * (w_mm * 1e-3) + 0.8 * (h_mm * 1e-3)))
        f_min_hz, f_max_hz = 0.0, min(f_tm0, f_te1)
        if f0_hz > f_max_hz:
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) excede o limite monomodo ({f_max_hz/1e9:.2f} GHz). Reduza h.")
        dims = {"W (mm)": w_mm, "h (mm)": h_mm, "W/h": w_mm / h_mm, "λg (mm)": lam_g_mm, "L (mm)": eff_L}

    # --- B. STRIPLINE ---
    elif structure == "Stripline":
        b_mm = 2.0 * h_mm
        w_mm = _stripline_synthesis(z0_target, b_mm, er) if is_synth else w_mm_in
        z0_calc = _stripline_analysis(w_mm, b_mm, er)
        er_eff = er
        lam_g_mm = (C0 / (f0_hz * np.sqrt(er_eff))) * 1e3
        eff_L = _resolve_length(lam_g_mm)
        f_min_hz = 0.0
        f_max_hz = C0 / (2.0 * np.sqrt(er) * ((w_mm * 1e-3) + 0.5 * np.pi * (b_mm * 1e-3)))
        dims = {"W (mm)": w_mm, "h = b/2 (mm)": h_mm, "b total (mm)": b_mm, "λg (mm)": lam_g_mm, "L (mm)": eff_L}

    # --- C. CPW e CBCPW ---
    elif structure in ("CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)"):
        is_cb = structure.startswith("CBCPW")
        eval_fn = _cbcpw_analysis if is_cb else _cpw_analysis
        s_mm = s_mm_in
        if is_synth:
            def res_fn(w_try):
                return eval_fn(w_try, s_mm, h_mm, er)[0] - z0_target
            if res_fn(0.05) * res_fn(25.0) < 0:
                w_mm = float(optimize.brentq(res_fn, 0.05, 25.0, xtol=1e-4))
            else:
                sol = optimize.minimize_scalar(lambda x: abs(res_fn(x)), bounds=(0.05, 25.0), method="bounded")
                w_mm = float(sol.x)
                warnings.append("Z0 alvo fora da faixa ideal para o gap S escolhido; ajustado para o valor mais próximo.")
        else:
            w_mm = w_mm_in

        z0_calc, er_eff = eval_fn(w_mm, s_mm, h_mm, er)
        lam_g_mm = (C0 / (f0_hz * np.sqrt(er_eff))) * 1e3
        eff_L = _resolve_length(lam_g_mm)
        f_min_hz = 0.0
        f_max_hz = C0 / (4.0 * (h_mm * 1e-3) * np.sqrt(max(er - 1.0, 0.01)))
        if is_cb and f0_hz > 0.7 * f_max_hz:
            warnings.append("Em CBCPW em alta frequência, utilize vias de costura (via-fence) com passo < λg/8.")
        dims = {
            "W central (mm)": w_mm,
            "Gap S (mm)": s_mm,
            "h (mm)": h_mm,
            "Razão k0 = W/(W+2S)": w_mm / (w_mm + 2.0 * s_mm),
            "λg (mm)": lam_g_mm,
            "L (mm)": eff_L,
        }

    # --- D. SLOTLINE ---
    elif structure == "Slotline":
        if is_synth:
            def res_slot(w_try):
                return _slotline_analysis(w_try, h_mm, er, f0_hz)[0] - z0_target
            w_lo, w_hi = 0.01 * h_mm, 1.0 * h_mm
            if res_slot(w_lo) * res_slot(w_hi) < 0:
                w_mm = float(optimize.brentq(res_slot, w_lo, w_hi, xtol=1e-4))
            else:
                sol = optimize.minimize_scalar(lambda x: abs(res_slot(x)), bounds=(w_lo, w_hi), method="bounded")
                w_mm = float(sol.x)
                warnings.append("Slotline opera idealmente entre 55 Ω e 150 Ω; W limitado a 0.01h–1.0h.")
        else:
            w_mm = w_mm_in
        z0_calc, er_eff = _slotline_analysis(w_mm, h_mm, er, f0_hz)
        lam_g_mm = (C0 / (f0_hz * np.sqrt(er_eff))) * 1e3
        eff_L = _resolve_length(lam_g_mm)
        f_min_hz = 0.01 * C0 / (h_mm * 1e-3)
        f_max_hz = 0.15 * C0 / (h_mm * 1e-3)
        dims = {"Fenda W (mm)": w_mm, "h (mm)": h_mm, "W/h": w_mm / h_mm, "λg (mm)": lam_g_mm, "L (mm)": eff_L}

    # --- E. CABO COAXIAL ---
    elif structure == "Cabo Coaxial":
        b_mm = coax_b_mm_in
        a_mm = (b_mm / np.exp((z0_target * np.sqrt(er)) / 60.0)) if is_synth else min(coax_a_mm_in, b_mm * 0.92)
        z0_calc = float((60.0 / np.sqrt(er)) * np.log(b_mm / a_mm))
        er_eff = er
        lam_g_mm = (C0 / (f0_hz * np.sqrt(er_eff))) * 1e3
        eff_L = _resolve_length(lam_g_mm)
        fc_te11 = C0 / (np.pi * np.sqrt(er) * ((a_mm + b_mm) * 1e-3))
        f_min_hz, f_max_hz = 0.0, 0.95 * fc_te11
        modes = [
            {"Modo": "TEM (Dominante)", "Tipo": "TEM", "fc_hz": 0.0},
            {"Modo": "TE_11 (1º Superior)", "Tipo": "TE", "fc_hz": float(fc_te11)},
        ]
        if f0_hz >= fc_te11:
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) acima do corte TE11 ({fc_te11/1e9:.2f} GHz)! Reduza o raio externo b.")
        dims = {
            "Raio Interno a (mm)": a_mm,
            "Raio Externo b (mm)": b_mm,
            "Diâmetro Interno 2a (mm)": 2 * a_mm,
            "Diâmetro Dielétrico 2b (mm)": 2 * b_mm,
            "λg (mm)": lam_g_mm,
            "L (mm)": eff_L,
        }

    # --- F. GUIA DE ONDA RETANGULAR ---
    elif structure == "Guia de Onda Retangular":
        if is_synth:
            fc10_target = f0_hz / 1.55
            a_mm = (C0 / (2.0 * fc10_target * np.sqrt(er))) * 1e3
            b_mm = a_mm / 2.0
        else:
            a_mm, b_mm = wg_a_mm_in, wg_b_mm_in

        modes = _rect_wg_modes(a_mm, b_mm, er, n_modes=8)
        fc1, fc2 = modes[0]["fc_hz"], modes[1]["fc_hz"]
        f_min_hz, f_max_hz = 1.25 * fc1, min(0.95 * fc2, 1.90 * fc1)

        if f0_hz > fc1:
            rt = np.sqrt(1.0 - (fc1 / f0_hz) ** 2)
            z0_calc = float((ETA0 / np.sqrt(er)) / rt)
            er_eff = float(er * rt**2)
            lam_g_mm = (C0 / (f0_hz * np.sqrt(er) * rt)) * 1e3
        else:
            z0_calc, er_eff, lam_g_mm = np.nan, 0.0, np.nan
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) abaixo do corte TE10 ({fc1/1e9:.2f} GHz)!")
        if f0_hz > fc2:
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) acima do 2º modo ({modes[1]['Modo']} em {fc2/1e9:.2f} GHz)!")
        eff_L = _resolve_length(lam_g_mm)
        dims = {"Largura a (mm)": a_mm, "Altura b (mm)": b_mm, "Razão a/b": a_mm / b_mm, "λg (mm)": lam_g_mm, "L (mm)": eff_L}

    # --- G. GUIA DE ONDA CIRCULAR ---
    elif structure == "Guia de Onda Circular":
        if is_synth:
            fc11_target = f0_hz / 1.16
            p11p = float(special.jnp_zeros(1, 1)[0])
            r_mm = ((C0 * p11p) / (2.0 * np.pi * fc11_target * np.sqrt(er))) * 1e3
        else:
            r_mm = circ_r_mm_in

        modes = _circ_wg_modes(r_mm, er, n_modes=8)
        fc1, fc2 = modes[0]["fc_hz"], modes[1]["fc_hz"]
        f_min_hz, f_max_hz = 1.05 * fc1, 0.95 * fc2

        if f0_hz > fc1:
            rt = np.sqrt(1.0 - (fc1 / f0_hz) ** 2)
            z0_calc = float((ETA0 / np.sqrt(er)) / rt)
            er_eff = float(er * rt**2)
            lam_g_mm = (C0 / (f0_hz * np.sqrt(er) * rt)) * 1e3
        else:
            z0_calc, er_eff, lam_g_mm = np.nan, 0.0, np.nan
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) abaixo do corte TE11 ({fc1/1e9:.2f} GHz)!")
        if f0_hz > fc2:
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) acima do 2º modo ({modes[1]['Modo']} em {fc2/1e9:.2f} GHz)!")
        eff_L = _resolve_length(lam_g_mm)
        dims = {"Raio a (mm)": r_mm, "Diâmetro 2a (mm)": 2.0 * r_mm, "λg (mm)": lam_g_mm, "L (mm)": eff_L}

    # --- H. SIW E TRANSIÇÃO TAPER MICROFITA-SIW ---
    else:
        is_trans = structure == "Transição Taper Microfita-SIW"
        d_mm, p_mm = siw_d_mm_in, siw_p_mm_in
        if p_mm > 2.0 * d_mm:
            warnings.append(f"Regra de vazamento SIW: p ({p_mm:.2f} mm) > 2d ({2*d_mm:.2f} mm). Reduza o passo p.")

        if is_synth:
            fc10_target = f0_hz / 1.50
            a_eff_mm = (C0 / (2.0 * fc10_target * np.sqrt(er))) * 1e3
            def res_siw(a_s):
                return (a_s - 1.08 * (d_mm**2) / p_mm + 0.1 * (d_mm**2) / a_s) - a_eff_mm
            a_siw_mm = float(optimize.brentq(res_siw, max(d_mm * 1.5, 0.5), a_eff_mm + 10.0 * d_mm))
        else:
            a_siw_mm = siw_a_mm_in
            a_eff_mm = a_siw_mm - 1.08 * (d_mm**2) / p_mm + 0.1 * (d_mm**2) / max(a_siw_mm, 0.5)

        modes = _siw_modes(a_eff_mm, er, n_modes=5)
        fc1 = modes[0]["fc_hz"]
        f_min_hz, f_max_hz = 1.25 * fc1, 1.90 * fc1

        if f0_hz > fc1:
            rt = np.sqrt(1.0 - (fc1 / f0_hz) ** 2)
            z_te10 = float((ETA0 / np.sqrt(er)) / rt)
            er_eff = float(er * rt**2)
            lam_g_mm = (C0 / (f0_hz * np.sqrt(er) * rt)) * 1e3
        else:
            z_te10, er_eff, lam_g_mm = np.nan, 0.0, np.nan
            warnings.append(f"f0 ({f0_hz/1e9:.2f} GHz) abaixo do corte TE10 do SIW ({fc1/1e9:.2f} GHz)!")

        eff_L = _resolve_length(lam_g_mm)

        if not is_trans:
            z0_calc = z_te10
            dims = {
                "Largura SIW a_SIW (mm)": a_siw_mm,
                "Largura Equiv. a_eff (mm)": a_eff_mm,
                "Diâmetro Via d (mm)": d_mm,
                "Passo p (mm)": p_mm,
                "Altura h (mm)": h_mm,
                "λg (mm)": lam_g_mm,
                "L (mm)": eff_L,
            }
        else:
            w50_mm = _microstrip_synthesis(z0_target, h_mm, er)
            _, er_eff_50 = _microstrip_analysis(w50_mm, h_mm, er)
            z_siw_pi = float((np.pi**2 / 8.0) * (h_mm / a_eff_mm) * z_te10) if not np.isnan(z_te10) else 25.0
            wt_raw = _microstrip_synthesis(max(z_siw_pi, 8.0), h_mm, er)
            wt_mm = float(np.clip(wt_raw, w50_mm * 1.15, 0.78 * a_siw_mm))
            z_wt, er_eff_wt = _microstrip_analysis(wt_mm, h_mm, er)

            er_eff_taper = 0.5 * (er_eff_50 + er_eff_wt)
            lam_g_taper_mm = (C0 / (f0_hz * np.sqrt(er_eff_taper))) * 1e3
            l_taper_mm = float(taper_lam_mult * lam_g_taper_mm)
            l_total_mm = 2.0 * feed_len_mm + 2.0 * l_taper_mm + eff_L

            z0_calc = z_siw_pi
            dims = {
                "Largura Microfita W50 (mm)": w50_mm,
                "Largura Final Taper Wt (mm)": wt_mm,
                "Comprimento Taper Lt (mm)": l_taper_mm,
                "Comp. Alimentação L_feed (mm)": feed_len_mm,
                "Largura SIW a_SIW (mm)": a_siw_mm,
                "Largura Equiv. a_eff (mm)": a_eff_mm,
                "Diâmetro Via d (mm)": d_mm,
                "Passo p (mm)": p_mm,
                "Z_SIW (PI) em f0 (Ω)": z_siw_pi,
                "Z_taper em Wt (Ω)": z_wt,
                "λg SIW (mm)": lam_g_mm,
                "L SIW (mm)": eff_L,
                "Comprimento Total (mm)": l_total_mm,
            }

    phase_deg = float((360.0 * eff_L) / lam_g_mm) if (not np.isnan(lam_g_mm) and lam_g_mm > 0) else np.nan
    phase_rad = float(np.radians(phase_deg)) if not np.isnan(phase_deg) else np.nan

    return {
        "structure": structure,
        "design_mode": design_mode,
        "is_waveguide": is_waveguide,
        "f0_hz": f0_hz,
        "er": er,
        "h_mm": h_mm,
        "tand": tand,
        "sigma": sigma,
        "length_mm": eff_L,
        "phase_deg": phase_deg,
        "phase_rad": phase_rad,
        "z0_target": z0_target,
        "z0_calc": z0_calc,
        "er_eff": er_eff,
        "lam_g_mm": lam_g_mm,
        "f_min_hz": f_min_hz,
        "f_max_hz": f_max_hz,
        "bw_hz": max(f_max_hz - f_min_hz, 0.0),
        "modes": modes,
        "dims": dims,
        "warnings": warnings,
    }


# =============================================================================
# 3. SIMULAÇÃO DE PARÂMETROS S (S21 e S11) VIA MATRIZ ABCD COM PERDAS
# =============================================================================
def _abcd_line(gamma: np.ndarray, zc: np.ndarray, length_m: float):
    gl = np.clip(np.real(gamma * length_m), -50.0, 50.0) + 1j * np.imag(gamma * length_m)
    ch, sh = np.cosh(gl), np.sinh(gl)
    zc_safe = np.where(np.abs(zc) < 1e-12, 1e-12 + 0j, zc)
    return ch, zc * sh, sh / zc_safe, ch


def _cascade_abcd(A1, B1, C1, D1, A2, B2, C2, D2):
    return (
        A1 * A2 + B1 * C2,
        A1 * B2 + B1 * D2,
        C1 * A2 + D1 * C2,
        C1 * B2 + D1 * D2,
    )


def simulate_tline_sparameters(res: dict, freqs_hz: np.ndarray, z_ref: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L_m = res["length_mm"] * 1e-3
    er, tand, sigma = res["er"], res["tand"], res["sigma"]
    rs = np.sqrt((np.pi * freqs_hz * MU0) / sigma)

    if res["structure"] == "Transição Taper Microfita-SIW":
        d = res["dims"]
        w50, wt = d["Largura Microfita W50 (mm)"], d["Largura Final Taper Wt (mm)"]
        lt_m = d["Comprimento Taper Lt (mm)"] * 1e-3
        lf_m = d["Comp. Alimentação L_feed (mm)"] * 1e-3
        a_eff_m = d["Largura Equiv. a_eff (mm)"] * 1e-3
        h_m = res["h_mm"] * 1e-3
        fc1 = res["modes"][0]["fc_hz"]
        z_port = z_ref if z_ref is not None else res["z0_target"]
        k0 = (2.0 * np.pi * freqs_hz) / C0

        def ms_segment_abcd(w_mm_seg: float, seg_len_m: float):
            z_s, er_s = _microstrip_analysis(w_mm_seg, res["h_mm"], er)
            q_fill = (er / er_s) * ((er_s - 1.0) / max(er - 1.0, 1e-6)) if er > 1.001 else 0.0
            a_d = 0.5 * k0 * np.sqrt(er_s) * q_fill * tand
            a_c = rs / (z_s * max(w_mm_seg * 1e-3, 1e-5))
            gam = (a_c + a_d) + 1j * k0 * np.sqrt(er_s)
            return _abcd_line(gam, np.full_like(freqs_hz, z_s, dtype=complex), seg_len_m)

        A, B, C, D = ms_segment_abcd(w50, lf_m)
        n_steps = 12
        w_steps = np.linspace(w50, wt, n_steps)
        for ws in w_steps:
            a2, b2, c2, d2 = ms_segment_abcd(float(ws), lt_m / n_steps)
            A, B, C, D = _cascade_abcd(A, B, C, D, a2, b2, c2, d2)

        eta_d = ETA0 / np.sqrt(er)
        k_d = k0 * np.sqrt(er)
        gamma_siw = np.zeros(len(freqs_hz), dtype=complex)
        z_siw = np.zeros(len(freqs_hz), dtype=complex)
        alpha_np = np.zeros(len(freqs_hz), dtype=float)
        above = freqs_hz > fc1 * 1.0005
        below = ~above
        pi_scale = (np.pi**2 / 8.0) * (h_m / a_eff_m)

        if np.any(above):
            f_a, k_a = freqs_hz[above], k_d[above]
            rt = np.sqrt(1.0 - (fc1 / f_a) ** 2)
            beta_a = k_a * rt
            alpha_d = (k_a**2 * tand) / (2.0 * beta_a)
            alpha_c = (rs[above] / (a_eff_m**3 * h_m * beta_a * k_a * eta_d)) * (2.0 * h_m * np.pi**2 + a_eff_m**3 * k_a**2)
            alpha_np[above] = alpha_c + alpha_d
            gamma_siw[above] = (alpha_c + alpha_d) + 1j * beta_a
            z_siw[above] = pi_scale * (eta_d / rt)

        if np.any(below):
            f_b = freqs_hz[below]
            evan = (2.0 * np.pi * np.sqrt(er) / C0) * np.sqrt(np.maximum(fc1**2 - f_b**2, 1e-6))
            alpha_np[below] = evan
            gamma_siw[below] = evan
            z_siw[below] = 1j * pi_scale * eta_d / np.maximum(np.sqrt(np.maximum((fc1 / np.maximum(f_b, 1e3)) ** 2 - 1.0, 1e-6)), 1e-3)

        a_s, b_s, c_s, d_s = _abcd_line(gamma_siw, z_siw, L_m)
        A, B, C, D = _cascade_abcd(A, B, C, D, a_s, b_s, c_s, d_s)

        for ws in w_steps[::-1]:
            a2, b2, c2, d2 = ms_segment_abcd(float(ws), lt_m / n_steps)
            A, B, C, D = _cascade_abcd(A, B, C, D, a2, b2, c2, d2)

        a_o, b_o, c_o, d_o = ms_segment_abcd(w50, lf_m)
        A, B, C, D = _cascade_abcd(A, B, C, D, a_o, b_o, c_o, d_o)

        denom = A + B / z_port + C * z_port + D
        denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0j, denom)
        s21 = 2.0 / denom
        s11 = (A + B / z_port - C * z_port - D) / denom
        return (
            20.0 * np.log10(np.maximum(np.abs(s21), 1e-12)),
            20.0 * np.log10(np.maximum(np.abs(s11), 1e-12)),
            alpha_np * 8.6858896,
        )

    if res["is_waveguide"]:
        fc1 = res["modes"][0]["fc_hz"]
        eta_d = ETA0 / np.sqrt(er)
        z_port = z_ref if (z_ref is not None and not np.isnan(z_ref)) else (
            res["z0_calc"] if not np.isnan(res["z0_calc"]) else eta_d * 1.3
        )
        gamma = np.zeros(len(freqs_hz), dtype=complex)
        z_line = np.zeros(len(freqs_hz), dtype=complex)
        alpha_np = np.zeros(len(freqs_hz), dtype=float)
        k_d = (2.0 * np.pi * freqs_hz * np.sqrt(er)) / C0

        if res["structure"] == "Guia de Onda Retangular":
            a_m, b_m = res["dims"]["Largura a (mm)"] * 1e-3, res["dims"]["Altura b (mm)"] * 1e-3
        elif res["structure"] == "SIW (Substrate Integrated Waveguide)":
            a_m, b_m = res["dims"]["Largura Equiv. a_eff (mm)"] * 1e-3, res["h_mm"] * 1e-3
        else:
            a_m = b_m = res["dims"]["Raio a (mm)"] * 1e-3

        above = freqs_hz > fc1 * 1.0005
        below = ~above
        if np.any(above):
            f_a, k_a = freqs_hz[above], k_d[above]
            rt = np.sqrt(1.0 - (fc1 / f_a) ** 2)
            beta_a = k_a * rt
            alpha_d = (k_a**2 * tand) / (2.0 * beta_a)
            if res["structure"] == "Guia de Onda Circular":
                alpha_c = (rs[above] / (a_m * eta_d * rt)) * ((fc1 / f_a) ** 2 + 1.0 / (1.8412**2 - 1.0))
            else:
                alpha_c = (rs[above] / (a_m**3 * b_m * beta_a * k_a * eta_d)) * (2.0 * b_m * np.pi**2 + a_m**3 * k_a**2)
            alpha_np[above] = alpha_c + alpha_d
            gamma[above] = (alpha_c + alpha_d) + 1j * beta_a
            z_line[above] = eta_d / rt

        if np.any(below):
            f_b = freqs_hz[below]
            evan = (2.0 * np.pi * np.sqrt(er) / C0) * np.sqrt(np.maximum(fc1**2 - f_b**2, 1e-6))
            alpha_np[below] = evan
            gamma[below] = evan
            z_line[below] = 1j * eta_d / np.maximum(np.sqrt(np.maximum((fc1 / np.maximum(f_b, 1e3)) ** 2 - 1.0, 1e-6)), 1e-3)
    else:
        z0, er_eff = res["z0_calc"], res["er_eff"]
        z_port = z_ref if z_ref is not None else res["z0_target"]
        k0 = (2.0 * np.pi * freqs_hz) / C0
        beta = k0 * np.sqrt(er_eff)
        if er > 1.001:
            is_inhom = res["structure"] in (
                "Microfita (Microstrip)", "CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)", "Slotline"
            )
            q_fill = (er / er_eff) * ((er_eff - 1.0) / (er - 1.0)) if is_inhom else 1.0
            alpha_d = 0.5 * k0 * np.sqrt(er_eff) * q_fill * tand
        else:
            alpha_d = np.zeros_like(freqs_hz)

        if res["structure"] == "Cabo Coaxial":
            a_m, b_m = res["dims"]["Raio Interno a (mm)"] * 1e-3, res["dims"]["Raio Externo b (mm)"] * 1e-3
            alpha_c = (rs / (2.0 * ETA0 / np.sqrt(er) * np.log(b_m / a_m))) * (1.0 / a_m + 1.0 / b_m)
        else:
            w_key = next(k for k in res["dims"] if "W" in k or "Fenda" in k)
            alpha_c = rs / (z0 * max(res["dims"][w_key] * 1e-3, 1e-5))

        alpha_np = alpha_c + alpha_d
        gamma = alpha_np + 1j * beta
        z_line = np.full_like(freqs_hz, z0, dtype=complex)

    A, B, C, D = _abcd_line(gamma, z_line, L_m)
    denom = A + B / z_port + C * z_port + D
    denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0j, denom)
    s21 = 2.0 / denom
    s11 = (A + B / z_port - C * z_port - D) / denom
    return (
        20.0 * np.log10(np.maximum(np.abs(s21), 1e-12)),
        20.0 * np.log10(np.maximum(np.abs(s11), 1e-12)),
        alpha_np * 8.6858896,
    )


# =============================================================================
# 4. DESENHO TÉCNICO 2D
# =============================================================================
def draw_structure_geometry(res: dict):
    structure = res["structure"]
    d = res["dims"]
    copper, sub_col, gnd_col, wg_col = "#D97706", "#86EFAC", "#475569", "#94A3B8"

    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.set_facecolor("#F8FAFC")

    if structure == "Microfita (Microstrip)":
        w, h = d["W (mm)"], d["h (mm)"]
        sub_w = max(5.0 * w, 6.0 * h)
        ax.add_patch(Rectangle((-sub_w / 2, 0), sub_w, h, fc=sub_col, ec="#166534", lw=1.2, label="Substrato"))
        ax.add_patch(Rectangle((-sub_w / 2, -0.15 * h), sub_w, 0.15 * h, fc=gnd_col, ec="black", lw=1.0, label="Plano de Terra"))
        ax.add_patch(Rectangle((-w / 2, h), w, max(0.08 * h, 0.08), fc=copper, ec="#78350F", lw=1.2, label="Trilha (W)"))
        ax.annotate(f"W = {w:.3f} mm", xy=(0, h + 0.12 * h), xytext=(0, h + 0.55 * h), ha="center", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#78350F"))
        ax.text(sub_w / 2 + 0.04 * sub_w, h / 2, f"h = {h:.3f} mm\nεr = {res['er']:.2f}", va="center", fontsize=9)
        ax.set_xlim(-sub_w * 0.62, sub_w * 0.78)
        ax.set_ylim(-0.4 * h, 2.0 * h)

    elif structure == "Stripline":
        w, b = d["W (mm)"], d["b total (mm)"]
        sub_w = max(5.0 * w, 4.0 * b)
        ax.add_patch(Rectangle((-sub_w / 2, 0), sub_w, b, fc=sub_col, ec="#166534", lw=1.2, label="Dielétrico"))
        ax.add_patch(Rectangle((-sub_w / 2, -0.08 * b), sub_w, 0.08 * b, fc=gnd_col, ec="black", label="Terras Paralelos"))
        ax.add_patch(Rectangle((-sub_w / 2, b), sub_w, 0.08 * b, fc=gnd_col, ec="black"))
        ax.add_patch(Rectangle((-w / 2, b / 2 - 0.04 * b), w, 0.08 * b, fc=copper, ec="#78350F", lw=1.2, label="Trilha Central"))
        ax.text(0, b / 2 + 0.14 * b, f"W = {w:.3f} mm", ha="center", fontweight="bold", color="#78350F")
        ax.text(sub_w / 2 + 0.04 * sub_w, b / 2, f"b = 2h = {b:.3f} mm\nεr = {res['er']:.2f}", va="center", fontsize=9)
        ax.set_xlim(-sub_w * 0.62, sub_w * 0.78)
        ax.set_ylim(-0.25 * b, 1.35 * b)

    elif structure in ("CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)"):
        is_cb = structure.startswith("CBCPW")
        w, s, h = d["W central (mm)"], d["Gap S (mm)"], d["h (mm)"]
        gnd_w = max(2.5 * w, 2.5 * h)
        sub_w = w + 2 * s + 2 * gnd_w
        t_c = max(0.08 * h, 0.06)
        ax.add_patch(Rectangle((-sub_w / 2, 0), sub_w, h, fc=sub_col, ec="#166534", lw=1.2, label="Substrato"))
        ax.add_patch(Rectangle((-w / 2, h), w, t_c, fc=copper, ec="#78350F", lw=1.2, label="Condutor Central"))
        ax.add_patch(Rectangle((-sub_w / 2, h), gnd_w, t_c, fc=gnd_col, ec="black", label="Terras Coplanares"))
        ax.add_patch(Rectangle((w / 2 + s, h), gnd_w, t_c, fc=gnd_col, ec="black"))
        if is_cb:
            ax.add_patch(Rectangle((-sub_w / 2, -0.14 * h), sub_w, 0.14 * h, fc="#1E293B", ec="black", label="Terra Inferior (CB)"))
        ax.text(0, h + 0.35 * h, f"W = {w:.3f} mm | S = {s:.3f} mm", ha="center", fontweight="bold", color="#78350F")
        ax.text(sub_w / 2 + 0.03 * sub_w, h / 2, f"h = {h:.3f} mm", va="center", fontsize=9)
        ax.set_xlim(-sub_w * 0.6, sub_w * 0.74)
        ax.set_ylim(-0.35 * h, 1.85 * h)

    elif structure == "Slotline":
        w, h = d["Fenda W (mm)"], d["h (mm)"]
        wing = max(4.0 * w, 3.0 * h)
        sub_w = w + 2 * wing
        t_c = max(0.08 * h, 0.06)
        ax.add_patch(Rectangle((-sub_w / 2, 0), sub_w, h, fc=sub_col, ec="#166534", lw=1.2, label="Substrato"))
        ax.add_patch(Rectangle((-sub_w / 2, h), wing, t_c, fc=copper, ec="#78350F", lw=1.2, label="Metalização"))
        ax.add_patch(Rectangle((w / 2, h), wing, t_c, fc=copper, ec="#78350F", lw=1.2))
        ax.annotate(f"Fenda W = {w:.3f} mm", xy=(0, h), xytext=(0, h + 0.55 * h), ha="center", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="crimson"))
        ax.set_xlim(-sub_w * 0.6, sub_w * 0.6)
        ax.set_ylim(-0.25 * h, 1.9 * h)

    elif structure == "Cabo Coaxial":
        a, b = d["Raio Interno a (mm)"], d["Raio Externo b (mm)"]
        ax.add_patch(Circle((0, 0), b * 1.15, fc=gnd_col, ec="black", lw=1.2, label="Blindagem Externa"))
        ax.add_patch(Circle((0, 0), b, fc=sub_col, ec="#166534", lw=1.2, label=f"Dielétrico (εr={res['er']:.2f})"))
        ax.add_patch(Circle((0, 0), a, fc=copper, ec="#78350F", lw=1.2, label="Condutor Interno"))
        ax.text(b * 1.35, 0.3 * b, f"a = {a:.3f} mm\nb = {b:.3f} mm\nb/a = {b/a:.2f}", fontsize=9.5, fontweight="bold")
        ax.set_xlim(-b * 1.5, b * 2.5)
        ax.set_ylim(-b * 1.35, b * 1.35)
        ax.set_aspect("equal")

    elif structure == "Guia de Onda Retangular":
        a, b = d["Largura a (mm)"], d["Altura b (mm)"]
        wall = max(0.08 * a, 0.8)
        ax.add_patch(Rectangle((-wall, -wall), a + 2 * wall, b + 2 * wall, fc=wg_col, ec="black", lw=1.2, label="Parede Metálica"))
        ax.add_patch(Rectangle((0, 0), a, b, fc="#E0F2FE" if res["er"] <= 1.05 else sub_col, ec="#0369A1", lw=1.5, label="Cavidade"))
        ax.text(a / 2, b / 2, f"a = {a:.2f} mm\nb = {b:.2f} mm\nTE10", ha="center", va="center", fontweight="bold", fontsize=10)
        ax.set_xlim(-a * 0.25, a * 1.25)
        ax.set_ylim(-b * 0.4, b * 1.4)
        ax.set_aspect("equal")

    elif structure == "Guia de Onda Circular":
        r = d["Raio a (mm)"]
        wall = max(0.1 * r, 0.8)
        ax.add_patch(Circle((0, 0), r + wall, fc=wg_col, ec="black", lw=1.2, label="Parede Metálica"))
        ax.add_patch(Circle((0, 0), r, fc="#E0F2FE" if res["er"] <= 1.05 else sub_col, ec="#0369A1", lw=1.5, label="Cavidade"))
        ax.plot([0, r], [0, 0], "r--", lw=1.5)
        ax.text(r * 0.5, r * 0.12, f"a = {r:.2f} mm", ha="center", fontweight="bold", color="crimson")
        ax.set_xlim(-r * 1.6, r * 1.6)
        ax.set_ylim(-r * 1.35, r * 1.35)
        ax.set_aspect("equal")

    elif structure == "SIW (Substrate Integrated Waveguide)":
        a_siw, dia, p, L = d["Largura SIW a_SIW (mm)"], d["Diâmetro Via d (mm)"], d["Passo p (mm)"], res["length_mm"]
        margin = max(2.5 * dia, 2.0)
        ax.add_patch(Rectangle((0, -a_siw / 2 - margin), L, a_siw + 2 * margin, fc=copper, ec="#78350F", alpha=0.85, label="Cobre Superior (SIW)"))
        n_vias = max(int(L / p), 2)
        for xv in np.linspace(p / 2, L - p / 2, n_vias):
            ax.add_patch(Circle((xv, a_siw / 2), dia / 2, fc="#1E293B", ec="white", lw=0.8))
            ax.add_patch(Circle((xv, -a_siw / 2), dia / 2, fc="#1E293B", ec="white", lw=0.8))
        ax.text(L * 0.5, 0, f"a_SIW = {a_siw:.2f} mm | L = {L:.2f} mm\nd = {dia:.2f} mm | p = {p:.2f} mm",
                color="white", ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#1E293B", alpha=0.8))
        ax.set_xlim(-L * 0.08, L * 1.08)
        ax.set_ylim(-(a_siw / 2 + margin * 1.5), a_siw / 2 + margin * 1.5)
        ax.set_aspect("equal")

    else:  # Transição Taper Microfita-SIW
        w50 = d["Largura Microfita W50 (mm)"]
        wt = d["Largura Final Taper Wt (mm)"]
        lt = d["Comprimento Taper Lt (mm)"]
        lf = d["Comp. Alimentação L_feed (mm)"]
        a_siw = d["Largura SIW a_SIW (mm)"]
        dia = d["Diâmetro Via d (mm)"]
        p = d["Passo p (mm)"]
        L_siw = res["length_mm"]
        margin = max(2.2 * dia, 2.0)
        y_sub = a_siw / 2.0 + margin
        L_tot = 2.0 * lf + 2.0 * lt + L_siw

        ax.add_patch(Rectangle((0, -y_sub), L_tot, 2 * y_sub, fc=sub_col, ec="#166534", alpha=0.45, label="Substrato"))
        ax.add_patch(Rectangle((0, -w50 / 2), lf, w50, fc=copper, ec="#78350F", lw=1.0, label="Cobre Superior"))
        t1 = Polygon([(lf, -w50 / 2), (lf + lt, -wt / 2), (lf + lt, wt / 2), (lf, w50 / 2)], closed=True, fc=copper, ec="#78350F", lw=1.0)
        ax.add_patch(t1)
        x_siw0 = lf + lt
        ax.add_patch(Rectangle((x_siw0, -y_sub), L_siw, 2 * y_sub, fc=copper, ec="#78350F", lw=1.0))
        x_t2 = x_siw0 + L_siw
        t2 = Polygon([(x_t2, -wt / 2), (x_t2 + lt, -w50 / 2), (x_t2 + lt, w50 / 2), (x_t2, wt / 2)], closed=True, fc=copper, ec="#78350F", lw=1.0)
        ax.add_patch(t2)
        ax.add_patch(Rectangle((x_t2 + lt, -w50 / 2), lf, w50, fc=copper, ec="#78350F", lw=1.0))

        n_vias = max(int(L_siw / p), 2)
        for xv in np.linspace(x_siw0 + p / 2, x_t2 - p / 2, n_vias):
            ax.add_patch(Circle((xv, a_siw / 2), dia / 2, fc="#1E293B", ec="white", lw=0.7))
            ax.add_patch(Circle((xv, -a_siw / 2), dia / 2, fc="#1E293B", ec="white", lw=0.7))

        ax.text(lf + lt / 2, wt / 2 + 1.0, f"Taper\nWt={wt:.2f}\nLt={lt:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(x_siw0 + L_siw / 2, 0, f"SIW (a_SIW={a_siw:.2f} mm, L={L_siw:.1f} mm)", color="white", ha="center", va="center",
                fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#1E293B", alpha=0.8))
        ax.set_xlim(-L_tot * 0.05, L_tot * 1.05)
        ax.set_ylim(-y_sub * 1.45, y_sub * 1.55)
        ax.set_aspect("equal")

    ax.set_xlabel("mm")
    ax.set_ylabel("mm")
    ax.set_title(f"Geometria — {structure}")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
