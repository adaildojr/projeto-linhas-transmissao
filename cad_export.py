import numpy as np


# =============================================================================
# 1. GERADOR DXF (FORMATO R12 ASCII PURO — SEM DEPENDÊNCIAS EXTERNAS)
# =============================================================================
def _dxf_polygon(pts: list[tuple[float, float]], layer: str = "COPPER") -> list[str]:
    out = []
    n = len(pts)
    for i in range(n):
        p1, p2 = pts[i], pts[(i + 1) % n]
        out.extend([
            "0", "LINE", "8", layer,
            "10", f"{p1[0]:.5f}", "20", f"{p1[1]:.5f}", "30", "0.0",
            "11", f"{p2[0]:.5f}", "21", f"{p2[1]:.5f}", "31", "0.0",
        ])
    return out


def _dxf_rect(x0: float, y0: float, dx: float, dy: float, layer: str = "COPPER") -> list[str]:
    return _dxf_polygon(
        [(x0, y0), (x0 + dx, y0), (x0 + dx, y0 + dy), (x0, y0 + dy)],
        layer,
    )


def _dxf_circle(cx: float, cy: float, r: float, layer: str = "VIAS") -> list[str]:
    return [
        "0", "CIRCLE", "8", layer,
        "10", f"{cx:.5f}", "20", f"{cy:.5f}", "30", "0.0",
        "40", f"{r:.5f}",
    ]


def generate_dxf(res: dict) -> str:
    """Gera arquivo DXF 2D em milímetros."""
    s = res["structure"]
    d = res["dims"]
    L = float(res["length_mm"])
    entities = []

    if s in ("Microfita (Microstrip)", "Stripline"):
        w = d["W (mm)"]
        sub_y = max(6.0 * w, 10.0)
        entities.extend(_dxf_rect(0.0, -w / 2.0, L, w, "COPPER"))
        entities.extend(_dxf_rect(0.0, -sub_y / 2.0, L, sub_y, "SUBSTRATE"))

    elif s in ("CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)"):
        w, gap = d["W central (mm)"], d["Gap S (mm)"]
        gnd_w = max(3.0 * w, 5.0)
        sub_y = w + 2.0 * gap + 2.0 * gnd_w
        entities.extend(_dxf_rect(0.0, -w / 2.0, L, w, "COPPER"))
        entities.extend(_dxf_rect(0.0, w / 2.0 + gap, L, gnd_w, "GROUND_TOP"))
        entities.extend(_dxf_rect(0.0, -(w / 2.0 + gap + gnd_w), L, gnd_w, "GROUND_TOP"))
        if s.startswith("CBCPW"):
            entities.extend(_dxf_rect(0.0, -sub_y / 2.0, L, sub_y, "GROUND_BOTTOM"))

    elif s == "Slotline":
        w = d["Fenda W (mm)"]
        wing = max(6.0 * w, 8.0)
        entities.extend(_dxf_rect(0.0, w / 2.0, L, wing, "COPPER"))
        entities.extend(_dxf_rect(0.0, -(w / 2.0 + wing), L, wing, "COPPER"))
        entities.extend(_dxf_rect(0.0, -w / 2.0, L, w, "SLOT"))

    elif s == "Cabo Coaxial":
        a, b = d["Raio Interno a (mm)"], d["Raio Externo b (mm)"]
        entities.extend(_dxf_circle(0.0, 0.0, a, "INNER_COND"))
        entities.extend(_dxf_circle(0.0, 0.0, b, "DIELECTRIC"))
        entities.extend(_dxf_circle(0.0, 0.0, b * 1.15, "OUTER_SHIELD"))

    elif s == "Guia de Onda Retangular":
        a, b = d["Largura a (mm)"], d["Altura b (mm)"]
        wall = max(0.08 * a, 1.0)
        entities.extend(_dxf_rect(0.0, 0.0, a, b, "CAVITY"))
        entities.extend(_dxf_rect(-wall, -wall, a + 2.0 * wall, b + 2.0 * wall, "WALL"))

    elif s == "Guia de Onda Circular":
        r = d["Raio a (mm)"]
        wall = max(0.1 * r, 1.0)
        entities.extend(_dxf_circle(0.0, 0.0, r, "CAVITY"))
        entities.extend(_dxf_circle(0.0, 0.0, r + wall, "WALL"))

    elif s == "SIW (Substrate Integrated Waveguide)":
        a_siw = d["Largura SIW a_SIW (mm)"]
        dia = d["Diâmetro Via d (mm)"]
        p = d["Passo p (mm)"]
        margin = max(2.5 * dia, 2.0)
        entities.extend(_dxf_rect(0.0, -(a_siw / 2.0 + margin), L, a_siw + 2.0 * margin, "COPPER"))
        n_vias = max(int(L / p), 2)
        for xv in np.linspace(p / 2.0, L - p / 2.0, n_vias):
            entities.extend(_dxf_circle(float(xv), a_siw / 2.0, dia / 2.0, "VIAS"))
            entities.extend(_dxf_circle(float(xv), -a_siw / 2.0, dia / 2.0, "VIAS"))

    else:  # Transição Taper Microfita-SIW (Back-to-Back)
        w50 = d["Largura Microfita W50 (mm)"]
        wt = d["Largura Final Taper Wt (mm)"]
        lt = d["Comprimento Taper Lt (mm)"]
        lf = d["Comp. Alimentação L_feed (mm)"]
        a_siw = d["Largura SIW a_SIW (mm)"]
        dia = d["Diâmetro Via d (mm)"]
        p = d["Passo p (mm)"]
        margin = max(2.2 * dia, 2.0)
        y_sub = a_siw / 2.0 + margin

        x1 = lf
        x2 = lf + lt
        x3 = lf + lt + L
        x4 = lf + 2.0 * lt + L
        x5 = x4 + lf

        top_outline = [
            (0.0, -w50 / 2.0), (x1, -w50 / 2.0), (x2, -wt / 2.0), (x2, -y_sub),
            (x3, -y_sub), (x3, -wt / 2.0), (x4, -w50 / 2.0), (x5, -w50 / 2.0),
            (x5, w50 / 2.0), (x4, w50 / 2.0), (x3, wt / 2.0), (x3, y_sub),
            (x2, y_sub), (x2, wt / 2.0), (x1, w50 / 2.0), (0.0, w50 / 2.0),
        ]
        entities.extend(_dxf_polygon(top_outline, "TOP_COPPER"))
        entities.extend(_dxf_rect(0.0, -y_sub, x5, 2.0 * y_sub, "SUBSTRATE"))

        n_vias = max(int(L / p), 2)
        for xv in np.linspace(x2 + p / 2.0, x3 - p / 2.0, n_vias):
            entities.extend(_dxf_circle(float(xv), a_siw / 2.0, dia / 2.0, "VIAS"))
            entities.extend(_dxf_circle(float(xv), -a_siw / 2.0, dia / 2.0, "VIAS"))

    header = [
        "0", "SECTION", "2", "HEADER",
        "9", "$INSUNITS", "70", "4",
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    footer = ["0", "ENDSEC", "0", "EOF"]
    return "\n".join(header + entities + footer) + "\n"


# =============================================================================
# 2. GERADOR DE SCRIPT PYTHON PARA ANSYS HFSS (AEDT 3D)
# =============================================================================
def generate_hfss_script(res: dict, f_start_ghz: float, f_stop_ghz: float) -> str:
    """Gera script Python (.py) completo para Ansys HFSS."""
    s = res["structure"]
    d = res["dims"]
    er, tand = float(res["er"]), float(res["tand"])
    h, L = float(res["h_mm"]), float(res["length_mm"])
    f0_ghz = float(res["f0_hz"] / 1e9)
    design_name = (
        s.split("(")[0]
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("ç", "c")
        .replace("ã", "a")
    )

    lines = [
        "# -*- coding: utf-8 -*-",
        f"# Script Ansys HFSS (AEDT) — {s}",
        f"# f0 = {f0_ghz:.3f} GHz | er = {er:.4f} | tand = {tand:.5f} | L = {L:.2f} mm",
        "# Uso: Ansys Electronics Desktop -> Tools -> Run Script...",
        "",
        "import ScriptEnv",
        'ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")',
        "oDesktop.RestoreWindow()",
        "oProject = oDesktop.NewProject()",
        f'oProject.InsertDesign("HFSS", "{design_name}", "DrivenModal", "")',
        f'oDesign = oProject.SetActiveDesign("{design_name}")',
        'oEditor = oDesign.SetActiveEditor("3D Modeler")',
        'oEditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])',
        "",
        "oDefMgr = oProject.GetDefinitionManager()",
        "oDefMgr.AddMaterial([",
        '    "NAME:Dieletrico_Custom",',
        '    "CoordinateSystemType:=", "Cartesian",',
        '    "BulkOrSurfaceType:=", 1,',
        '    ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],',
        f'    "permittivity:=", "{er:.4f}",',
        f'    "dielectric_loss_tangent:=", "{tand:.5f}",',
        "])",
        'oBoundary = oDesign.GetModule("BoundarySetup")',
        "",
    ]

    if s == "Microfita (Microstrip)":
        w = d["W (mm)"]
        sub_y = max(8.0 * w, 10.0 * h)
        air_z = max(12.0 * h, 10.0)
        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{h:.4f}mm"], ["NAME:Attributes", "Name:=", "Substrate", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Ground"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-w/2:.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Trace"])',
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{h + air_z:.4f}mm"], ["NAME:Attributes", "Name:=", "AirBox", "Transparency:=", 0.9, "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-3*w:.4f}mm", "ZStart:=", "0mm", "Width:=", "{6*w:.4f}mm", "Height:=", "{5*h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{L:.4f}mm", "YStart:=", "{-3*w:.4f}mm", "ZStart:=", "0mm", "Width:=", "{6*w:.4f}mm", "Height:=", "{5*h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignPerfectE(["NAME:PerfE_Metal", "Objects:=", ["Trace", "Ground"], "InfGroundPlane:=", False])',
            'oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"]])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
        ])

    elif s == "Stripline":
        w, b = d["W (mm)"], d["b total (mm)"]
        sub_y = max(8.0 * w, 6.0 * b)
        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{b:.4f}mm"], ["NAME:Attributes", "Name:=", "Substrate", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-w/2:.4f}mm", "ZStart:=", "{b/2:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Trace"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "GndBot"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "{b:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "GndTop"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{sub_y:.4f}mm", "Height:=", "{b:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{L:.4f}mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{sub_y:.4f}mm", "Height:=", "{b:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignPerfectE(["NAME:PerfE_Metal", "Objects:=", ["Trace", "GndBot", "GndTop"], "InfGroundPlane:=", False])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
        ])

    elif s in ("CPW (Coplanar Waveguide)", "CBCPW (Conductor-Backed CPW)", "Slotline"):
        is_cb = s.startswith("CBCPW")
        is_cpw = s.startswith("CPW") or is_cb
        w = d["W central (mm)"] if is_cpw else d["Fenda W (mm)"]
        gap = d["Gap S (mm)"] if is_cpw else 0.0
        gnd_w = max(4.0 * w, 5.0 * h)
        sub_y = (w + 2.0 * gap + 2.0 * gnd_w) if is_cpw else (w + 2.0 * gnd_w)
        air_z = max(8.0 * h, 8.0)
        z_bot = 0.0 if is_cb else -air_z / 2.0
        z_sz = (h + air_z) if is_cb else (h + 1.5 * air_z)

        lines.append(
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{h:.4f}mm"], ["NAME:Attributes", "Name:=", "Substrate", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])'
        )
        if is_cpw:
            metal_objs = ["SignalTrace", "GndPos", "GndNeg"]
            lines.extend([
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-w/2:.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "SignalTrace"])',
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{w/2+gap:.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{gnd_w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "GndPos"])',
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-(w/2+gap+gnd_w):.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{gnd_w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "GndNeg"])',
            ])
            if is_cb:
                lines.append(
                    f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "GndBottom"])'
                )
                metal_objs.append("GndBottom")
            lines.append(f'oBoundary.AssignPerfectE(["NAME:PerfE_Metal", "Objects:=", {metal_objs}, "InfGroundPlane:=", False])')
        else:
            lines.extend([
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{w/2:.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{gnd_w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "MetalPos"])',
                f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-(w/2+gnd_w):.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{gnd_w:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "MetalNeg"])',
                'oBoundary.AssignPerfectE(["NAME:PerfE_Metal", "Objects:=", ["MetalPos", "MetalNeg"], "InfGroundPlane:=", False])',
            ])

        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "{z_bot:.4f}mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{z_sz:.4f}mm"], ["NAME:Attributes", "Name:=", "AirBox", "Transparency:=", 0.9, "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "{z_bot:.4f}mm", "Width:=", "{sub_y:.4f}mm", "Height:=", "{z_sz:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{L:.4f}mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "{z_bot:.4f}mm", "Width:=", "{sub_y:.4f}mm", "Height:=", "{z_sz:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"]])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
        ])

    elif s == "Cabo Coaxial":
        a, b = d["Raio Interno a (mm)"], d["Raio Externo b (mm)"]
        lines.extend([
            f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "0mm", "Radius:=", "{b:.4f}mm", "Height:=", "{L:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "0"], ["NAME:Attributes", "Name:=", "Dielectric", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "0mm", "Radius:=", "{a:.4f}mm", "Height:=", "{L:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "0"], ["NAME:Attributes", "Name:=", "InnerCond", "MaterialValue:=", "\\"copper\\"", "SolveInside:=", False])',
            'oEditor.Subtract(["NAME:Selections", "Blank Parts:=", "Dielectric", "Tool Parts:=", "InnerCond"], ["NAME:SubtractParameters", "KeepOriginals:=", True])',
            'oBoundary.AssignWavePort(["NAME:1", "Faces:=", [7], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
            'oBoundary.AssignWavePort(["NAME:2", "Faces:=", [8], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
        ])

    elif s == "Guia de Onda Retangular":
        a, b = d["Largura a (mm)"], d["Altura b (mm)"]
        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "0mm", "ZPosition:=", "0mm", "XSize:=", "{a:.4f}mm", "YSize:=", "{b:.4f}mm", "ZSize:=", "{L:.4f}mm"], ["NAME:Attributes", "Name:=", "Waveguide_Cavity", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "0mm", "ZStart:=", "0mm", "Width:=", "{a:.4f}mm", "Height:=", "{b:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "0mm", "ZStart:=", "{L:.4f}mm", "Width:=", "{a:.4f}mm", "Height:=", "{b:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 3, "RenormalizeAllTerminals:=", False])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 3, "RenormalizeAllTerminals:=", False])',
        ])

    elif s == "Guia de Onda Circular":
        r = d["Raio a (mm)"]
        lines.extend([
            f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "0mm", "Radius:=", "{r:.4f}mm", "Height:=", "{L:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "0"], ["NAME:Attributes", "Name:=", "Circular_WG", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateCircle(["NAME:CircleParameters", "IsCovered:=", True, "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "0mm", "Radius:=", "{r:.4f}mm", "WhichAxis:=", "Z", "NumSegments:=", "0"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateCircle(["NAME:CircleParameters", "IsCovered:=", True, "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "{L:.4f}mm", "Radius:=", "{r:.4f}mm", "WhichAxis:=", "Z", "NumSegments:=", "0"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 3, "RenormalizeAllTerminals:=", False])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 3, "RenormalizeAllTerminals:=", False])',
        ])

    elif s == "SIW (Substrate Integrated Waveguide)":
        a_siw = d["Largura SIW a_SIW (mm)"]
        dia = d["Diâmetro Via d (mm)"]
        p = d["Passo p (mm)"]
        sub_y = a_siw + 2.0 * max(2.5 * dia, 2.0)
        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-sub_y/2:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{L:.4f}mm", "YSize:=", "{sub_y:.4f}mm", "ZSize:=", "{h:.4f}mm"], ["NAME:Attributes", "Name:=", "SIW_Substrate", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "SIW_Bot"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-sub_y/2:.4f}mm", "ZStart:=", "{h:.4f}mm", "Width:=", "{L:.4f}mm", "Height:=", "{sub_y:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "SIW_Top"])',
        ])
        for idx, xv in enumerate(np.linspace(p / 2.0, L - p / 2.0, max(int(L / p), 2))):
            lines.append(
                f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "{xv:.4f}mm", "YCenter:=", "{a_siw/2:.4f}mm", "ZCenter:=", "0mm", "Radius:=", "{dia/2:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "12"], ["NAME:Attributes", "Name:=", "Via_Pos_{idx}", "MaterialValue:=", "\\"pec\\"", "SolveInside:=", False])'
            )
            lines.append(
                f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "{xv:.4f}mm", "YCenter:=", "{-a_siw/2:.4f}mm", "ZCenter:=", "0mm", "Radius:=", "{dia/2:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "12"], ["NAME:Attributes", "Name:=", "Via_Neg_{idx}", "MaterialValue:=", "\\"pec\\"", "SolveInside:=", False])'
            )
        lines.extend([
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-a_siw/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{a_siw:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{L:.4f}mm", "YStart:=", "{-a_siw/2:.4f}mm", "ZStart:=", "0mm", "Width:=", "{a_siw:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignPerfectE(["NAME:PerfE_SIW", "Objects:=", ["SIW_Bot", "SIW_Top"], "InfGroundPlane:=", False])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 2, "RenormalizeAllTerminals:=", False])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 2, "RenormalizeAllTerminals:=", False])',
        ])

    else:  # Transição Taper Microfita-SIW (Back-to-Back 3D)
        w50 = d["Largura Microfita W50 (mm)"]
        wt = d["Largura Final Taper Wt (mm)"]
        lt = d["Comprimento Taper Lt (mm)"]
        lf = d["Comp. Alimentação L_feed (mm)"]
        a_siw = d["Largura SIW a_SIW (mm)"]
        dia = d["Diâmetro Via d (mm)"]
        p = d["Passo p (mm)"]
        y_sub = a_siw / 2.0 + max(2.2 * dia, 2.0)

        x1 = lf
        x2 = lf + lt
        x3 = lf + lt + L
        x4 = lf + 2.0 * lt + L
        x5 = x4 + lf
        air_z = max(10.0 * h, 10.0)

        pts = [
            (0.0, -w50 / 2.0), (x1, -w50 / 2.0), (x2, -wt / 2.0), (x2, -y_sub),
            (x3, -y_sub), (x3, -wt / 2.0), (x4, -w50 / 2.0), (x5, -w50 / 2.0),
            (x5, w50 / 2.0), (x4, w50 / 2.0), (x3, wt / 2.0), (x3, y_sub),
            (x2, y_sub), (x2, wt / 2.0), (x1, w50 / 2.0), (0.0, w50 / 2.0),
        ]
        pl_pts = '["NAME:PolylinePoints", ' + ", ".join(
            f'["NAME:PLPoint", "X:=", "{px:.4f}mm", "Y:=", "{py:.4f}mm", "Z:=", "{h:.4f}mm"]'
            for px, py in pts
        ) + "]"
        pl_segs = '["NAME:PolylineSegments", ' + ", ".join(
            f'["NAME:PLSegment", "SegmentType:=", "Line", "StartIndex:=", {i}, "NoOfPoints:=", 2]'
            for i in range(len(pts) - 1)
        ) + "]"

        lines.extend([
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-y_sub:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{x5:.4f}mm", "YSize:=", "{2*y_sub:.4f}mm", "ZSize:=", "{h:.4f}mm"], ["NAME:Attributes", "Name:=", "Substrate", "MaterialValue:=", "\\"Dieletrico_Custom\\"", "SolveInside:=", True])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-y_sub:.4f}mm", "ZStart:=", "0mm", "Width:=", "{x5:.4f}mm", "Height:=", "{2*y_sub:.4f}mm", "WhichAxis:=", "Z"], ["NAME:Attributes", "Name:=", "Ground"])',
            f'oEditor.CreatePolyline(["NAME:PolylineParameters", "IsPolylineCovered:=", True, "IsPolylineClosed:=", True, {pl_pts}, {pl_segs}], ["NAME:Attributes", "Name:=", "Top_SIW_Taper"])',
            f'oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", "0mm", "YPosition:=", "{-y_sub:.4f}mm", "ZPosition:=", "0mm", "XSize:=", "{x5:.4f}mm", "YSize:=", "{2*y_sub:.4f}mm", "ZSize:=", "{h + air_z:.4f}mm"], ["NAME:Attributes", "Name:=", "AirBox", "Transparency:=", 0.9, "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True])',
        ])
        for idx, xv in enumerate(np.linspace(x2 + p / 2.0, x3 - p / 2.0, max(int(L / p), 2))):
            lines.append(
                f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "{xv:.4f}mm", "YCenter:=", "{a_siw/2:.4f}mm", "ZCenter:=", "0mm", "Radius:=", "{dia/2:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "12"], ["NAME:Attributes", "Name:=", "Via_Pos_{idx}", "MaterialValue:=", "\\"pec\\"", "SolveInside:=", False])'
            )
            lines.append(
                f'oEditor.CreateCylinder(["NAME:CylinderParameters", "XCenter:=", "{xv:.4f}mm", "YCenter:=", "{-a_siw/2:.4f}mm", "ZCenter:=", "0mm", "Radius:=", "{dia/2:.4f}mm", "Height:=", "{h:.4f}mm", "WhichAxis:=", "Z", "NumSides:=", "12"], ["NAME:Attributes", "Name:=", "Via_Neg_{idx}", "MaterialValue:=", "\\"pec\\"", "SolveInside:=", False])'
            )
        lines.extend([
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "0mm", "YStart:=", "{-3*w50:.4f}mm", "ZStart:=", "0mm", "Width:=", "{6*w50:.4f}mm", "Height:=", "{5*h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port1"])',
            f'oEditor.CreateRectangle(["NAME:RectangleParameters", "IsCovered:=", True, "XStart:=", "{x5:.4f}mm", "YStart:=", "{-3*w50:.4f}mm", "ZStart:=", "0mm", "Width:=", "{6*w50:.4f}mm", "Height:=", "{5*h:.4f}mm", "WhichAxis:=", "X"], ["NAME:Attributes", "Name:=", "Port2"])',
            'oBoundary.AssignPerfectE(["NAME:PerfE_Metal", "Objects:=", ["Top_SIW_Taper", "Ground"], "InfGroundPlane:=", False])',
            'oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"]])',
            'oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
            'oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 1, "RenormalizeAllTerminals:=", True])',
        ])

    lines.extend([
        "",
        'oAnalysis = oDesign.GetModule("AnalysisSetup")',
        f'oAnalysis.InsertSetup("HfssDriven", ["NAME:Setup1", "Frequency:=", "{f0_ghz:.4f}GHz", "MaxDeltaS:=", 0.02, "MaximumPasses:=", 12, "MinimumPasses:=", 2, "MinimumConvergedPasses:=", 1, "PercentRefinement:=", 30])',
        f'oAnalysis.InsertFrequencySweep("Setup1", ["NAME:Sweep", "IsEnabled:=", True, "RangeType:=", "LinearCount", "RangeStart:=", "{f_start_ghz:.4f}GHz", "RangeEnd:=", "{f_stop_ghz:.4f}GHz", "RangeCount:=", 401, "Type:=", "Interpolating", "SaveFields:=", False])',
        "oEditor.FitAll()",
    ])
    return "\n".join(lines) + "\n"
