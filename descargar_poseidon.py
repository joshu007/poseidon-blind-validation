# -*- coding: utf-8 -*-
"""
descargar_poseidon.py
=====================
Descarga SOLO un subcubo alrededor de cada pozo de la sismica Poseidon 3D
(TGS / ConocoPhillips, NW Shelf, Australia; licencia CC BY 4.0), desde el
repositorio publico de AWS (no requiere cuenta):  s3://tgs-opendata-poseidon

Volumenes: near_stack, mid_stack, far_stack, full_stack_agc (formato MDIO / zarr v2)
Geometria: 3437 inlines x 5053 crosslines x 1501 muestras (4 ms, 0-6 s)

Uso (en tu PC, con Python 3.9+):
    pip install zarr numcodecs fsspec s3fs pyproj segyio matplotlib
    python descargar_poseidon.py --geometria          # 1) geometria, CRS y mapa (descarga ~50 MB)
    python descargar_poseidon.py                      # 2) subcubos alrededor de los pozos (pozos_poseidon.csv)
    python descargar_poseidon.py --mitad 40 --tmin 2500 --tmax 5000   # ventana personalizada

pozos_poseidon.csv (una fila por pozo; coordenadas de superficie del encabezado del pozo en NOPIMS):
    pozo,lat,lon
    Poseidon-1,-13.xxxxx,123.xxxxx
  (alternativa: columnas pozo,x,y  en el mismo sistema que la sismica, que el modo --geometria reporta)

Autor: J. Teruya (IEE-USP)
"""
import argparse, json, os, sys, time
import numpy as np

BUCKET = "tgs-opendata-poseidon"
VOLS = ["near_stack", "mid_stack", "far_stack", "full_stack_agc"]
# Sistemas candidatos para las coordenadas CDP (se elige automaticamente)
EPSG_CANDIDATOS = [28351, 28350, 28352, 7851, 7850, 7852, 32751, 32750, 32752]
REF_LATLON = (-13.233, 122.200)   # referencia aproximada del levantamiento (TerraNubis: S13°14' E122°12')


# --------------------------------------------------------------------------- acceso
def abrir(vol, local=None):
    """Abre un volumen MDIO (zarr v2) remoto en S3 de forma anonima, o local (pruebas)."""
    import zarr
    if local:
        return zarr.open_group(os.path.join(local, f"{vol}.mdio"), mode="r")
    url = f"s3://{BUCKET}/{vol}.mdio"
    try:  # zarr >= 3
        return zarr.open_group(url, mode="r", storage_options={"anon": True})
    except TypeError:  # zarr 2.x
        import fsspec
        return zarr.open_group(fsspec.get_mapper(url, anon=True), mode="r")


def leer_headers(g, il_idx, xl_idx):
    """Lee cdp-x / cdp-y (con escalar SEG-Y) en posiciones (indices) puntuales via 'headers' (chunks pequeños)."""
    h = g["headers"]
    out = []
    for i, j in zip(il_idx, xl_idx):
        rec = h[int(i), int(j)]
        sc = int(rec["scalar_apply_coords"])
        f = (1.0 / abs(sc)) if sc < 0 else (float(sc) if sc > 0 else 1.0)
        out.append((float(rec["cdp-x"]) * f, float(rec["cdp-y"]) * f))
    return np.array(out)


# --------------------------------------------------------------------------- geometria
def geometria(g, n=9):
    """Ajusta la transformacion afin (indice inline, indice crossline) -> (x, y) con trazas vivas."""
    il = np.asarray(g["inline"][:]); xl = np.asarray(g["crossline"][:]); t = np.asarray(g["time"][:])
    ni, nj = len(il), len(xl)
    ii, jj = np.meshgrid(np.linspace(0, ni - 1, n).astype(int), np.linspace(0, nj - 1, n).astype(int), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    xy = leer_headers(g, ii, jj)
    vivo = (np.abs(xy[:, 0]) > 1) & (np.abs(xy[:, 1]) > 1)
    if vivo.sum() < 6:
        raise RuntimeError("Muy pocas trazas con coordenadas validas para ajustar la geometria.")
    A = np.c_[ii[vivo], jj[vivo], np.ones(vivo.sum())]
    cx, *_ = np.linalg.lstsq(A, xy[vivo, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, xy[vivo, 1], rcond=None)
    res = np.hypot(A @ cx - xy[vivo, 0], A @ cy - xy[vivo, 1])
    return dict(il=il, xl=xl, t=t, cx=cx, cy=cy, resid_max=float(res.max()), n_pts=int(vivo.sum()))


def idx_a_xy(G, i, j):
    return G["cx"][0] * i + G["cx"][1] * j + G["cx"][2], G["cy"][0] * i + G["cy"][1] * j + G["cy"][2]


def xy_a_idx(G, x, y):
    M = np.array([[G["cx"][0], G["cx"][1]], [G["cy"][0], G["cy"][1]]])
    i, j = np.linalg.solve(M, np.array([x - G["cx"][2], y - G["cy"][2]]))
    return i, j


def detectar_crs(G):
    """Prueba sistemas proyectados y elige el que ubica el centro del levantamiento cerca de la referencia."""
    from pyproj import Transformer
    ni, nj = len(G["il"]), len(G["xl"])
    xc, yc = idx_a_xy(G, (ni - 1) / 2, (nj - 1) / 2)
    mejor = None
    for e in EPSG_CANDIDATOS:
        try:
            tr = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
            lon, lat = tr.transform(xc, yc)
        except Exception:
            continue
        d = np.hypot(lat - REF_LATLON[0], lon - REF_LATLON[1])
        if np.isfinite(d) and (mejor is None or d < mejor[1]):
            mejor = (e, d, lat, lon)
    return mejor


# --------------------------------------------------------------------------- pozos
def leer_pozos(csv_path, G, epsg):
    """Lee el CSV de pozos (sin pandas) y devuelve una lista de dicts con su posicion en la grilla."""
    import csv
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        filas = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]
    if not filas:
        raise ValueError("El CSV de pozos esta vacio.")
    usa_latlon = "lat" in filas[0] and "lon" in filas[0]
    cols = ("lon", "lat") if usa_latlon else ("x", "y")
    if not all(c in filas[0] for c in cols):
        raise ValueError("El CSV debe tener columnas pozo,lat,lon  o  pozo,x,y")
    validos, sin = [], []
    for r in filas:
        try:
            a_, b_ = float(r[cols[0]]), float(r[cols[1]])
        except ValueError:
            sin.append(r.get("pozo", "?")); continue
        r["_a"], r["_b"] = a_, b_; validos.append(r)
    if sin:
        print("  (sin coordenadas, se omiten:", ", ".join(sin), ")")
    if not validos:
        raise ValueError("Ningun pozo tiene coordenadas en el CSV.")
    if usa_latlon:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    ni, nj = len(G["il"]), len(G["xl"])
    for r in validos:
        x, y = tr.transform(r["_a"], r["_b"]) if usa_latlon else (r["_a"], r["_b"])
        i, j = xy_a_idx(G, x, y)
        r["x"], r["y"] = float(x), float(y)
        r["il_idx"], r["xl_idx"] = int(round(i)), int(round(j))
        r["dentro"] = bool(0 <= i <= ni - 1 and 0 <= j <= nj - 1)
        r["inline"] = int(G["il"][min(max(r["il_idx"], 0), ni - 1)])
        r["crossline"] = int(G["xl"][min(max(r["xl_idx"], 0), nj - 1)])
    return validos


def guardar_pozos(pozos, path):
    import csv
    campos = ["pozo", "x", "y", "inline", "crossline", "dentro"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore"); w.writeheader(); w.writerows(pozos)


# --------------------------------------------------------------------------- salida SEG-Y
def escribir_segy(path, cubo, il_vals, xl_vals, G, i0, j0, dt_ms, t0_ms=0.0):
    import segyio
    nil, nxl, ns = cubo.shape
    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.format = 5  # IEEE float
    spec.samples = t0_ms + np.arange(ns) * dt_ms
    spec.ilines = il_vals; spec.xlines = xl_vals
    with segyio.create(path, spec) as f:
        k = 0
        for a in range(nil):
            for b in range(nxl):
                x, y = idx_a_xy(G, i0 + a, j0 + b)
                f.header[k] = {segyio.su.iline: int(il_vals[a]), segyio.su.xline: int(xl_vals[b]),
                               segyio.su.cdpx: int(round(x * 100)), segyio.su.cdpy: int(round(y * 100)),
                               segyio.su.scalco: -100, segyio.su.ns: ns, segyio.su.dt: int(dt_ms * 1000),
                               segyio.su.delrt: int(round(t0_ms))}
                f.trace[k] = np.ascontiguousarray(cubo[a, b], dtype=np.float32)
                k += 1
        f.bin.update(hns=ns, hdt=int(dt_ms * 1000), format=5)


# --------------------------------------------------------------------------- principal
def main():
    p = argparse.ArgumentParser(description="Subcubos Poseidon 3D alrededor de pozos")
    p.add_argument("--geometria", action="store_true", help="solo geometria/CRS/mapa")
    p.add_argument("--pozos", default="pozos_poseidon.csv")
    p.add_argument("--salida", default=".")
    p.add_argument("--mitad", type=int, default=50, help="semiancho en trazas (inline y crossline)")
    p.add_argument("--tmin", type=float, default=0.0, help="ms")
    p.add_argument("--tmax", type=float, default=6000.0, help="ms")
    p.add_argument("--vols", default=",".join(VOLS))
    p.add_argument("--epsg", type=int, default=None, help="forzar EPSG de las coordenadas CDP")
    p.add_argument("--local", default=None, help="(pruebas) carpeta con *.mdio locales")
    p.add_argument("--area", default=None, help="IL0,IL1,XL0,XL1 (numeros de linea): descarga un rectangulo")
    a = p.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    print("Abriendo near_stack para geometria ...")
    g = abrir("near_stack", a.local)
    G = geometria(g)
    print(f"  inlines {G['il'][0]}-{G['il'][-1]} ({len(G['il'])}), crosslines {G['xl'][0]}-{G['xl'][-1]} ({len(G['xl'])}), "
          f"tiempo {G['t'][0]}-{G['t'][-1]} ms ({len(G['t'])} muestras)")
    di = np.hypot(G["cx"][0], G["cy"][0]); dj = np.hypot(G["cx"][1], G["cy"][1])
    print(f"  bin: {di:.2f} m (paso inline) x {dj:.2f} m (paso crossline); residuo ajuste afin {G['resid_max']:.2f} m ({G['n_pts']} pts)")
    if a.epsg:
        epsg = a.epsg; print(f"  EPSG forzado: {epsg}")
    else:
        e, d, lat, lon = detectar_crs(G)
        epsg = e
        print(f"  CRS detectado: EPSG:{e}  -> centro del levantamiento en lat {lat:.3f}, lon {lon:.3f} "
              f"(distancia a referencia {d:.2f}°){'  ** REVISAR **' if d > 1.5 else ''}")
    geo = dict(epsg=epsg, cx=list(map(float, G["cx"])), cy=list(map(float, G["cy"])),
               inline=[int(G["il"][0]), int(G["il"][-1])], crossline=[int(G["xl"][0]), int(G["xl"][-1])],
               dt_ms=float(G["t"][1] - G["t"][0]), nota="x = cx0*i + cx1*j + cx2 (i,j = indices 0-based)")
    json.dump(geo, open(os.path.join(a.salida, "geometria_poseidon.json"), "w"), indent=2)

    if a.area:   # ---- modo area: rectangulo por numeros de inline/crossline ----
        il0, il1, xl0, xl1 = [int(x) for x in a.area.split(",")]
        i0 = int(np.searchsorted(G["il"], il0)); i1 = int(np.searchsorted(G["il"], il1, side="right"))
        j0 = int(np.searchsorted(G["xl"], xl0)); j1 = int(np.searchsorted(G["xl"], xl1, side="right"))
        dt = geo["dt_ms"]; k0 = max(int(round((a.tmin - G["t"][0]) / dt)), 0)
        k1 = min(int(round((a.tmax - G["t"][0]) / dt)) + 1, len(G["t"]))
        print(f"\nArea IL {G['il'][i0]}-{G['il'][i1-1]} x XL {G['xl'][j0]}-{G['xl'][j1-1]} "
              f"({i1-i0} x {j1-j0} trazas), {G['t'][k0]}-{G['t'][k1-1]} ms")
        for vol in a.vols.split(","):
            out = os.path.join(a.salida, f"AREA_{vol}_il{G['il'][i0]}-{G['il'][i1-1]}_xl{G['xl'][j0]}-{G['xl'][j1-1]}.sgy")
            if os.path.exists(out):
                print(f"  ya existe {os.path.basename(out)}"); continue
            t1 = time.time(); gv = g if vol == "near_stack" else abrir(vol, a.local)
            cubo = np.asarray(gv["seismic"][i0:i1, j0:j1, k0:k1])
            print(f"  {vol}: leido {cubo.shape} ({cubo.nbytes/1e6:.0f} MB, {time.time()-t1:.0f} s); escribiendo SEG-Y ...")
            escribir_segy(out, cubo, G["il"][i0:i1], G["xl"][j0:j1], G, i0, j0, dt, float(G["t"][k0]))
            print(f"  {os.path.basename(out)} listo ({time.time()-t1:.0f} s)")
        print("\nListo. Archivos en", a.salida)
        return

    if a.geometria or not os.path.exists(a.pozos):
        if not os.path.exists(a.pozos):
            print(f"\nNo encontre {a.pozos}. Completa ese CSV (pozo,lat,lon) con los datos de NOPIMS y vuelve a ejecutar.")
        try:  # mapa de cobertura con trace_mask decimado
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
            m = np.asarray(g["trace_mask"][::10, ::10]).astype(float)
            print(f"  trazas vivas (muestra decimada): {100*m.mean():.1f}%")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(m.T, origin="lower", cmap=ListedColormap(["white", "#b0b0b0"]), vmin=0, vmax=1,
                      aspect="auto", extent=[G["il"][0], G["il"][-1], G["xl"][0], G["xl"][-1]])
            if os.path.exists(a.pozos):
                pz = leer_pozos(a.pozos, G, epsg)
                ax.scatter([r["inline"] for r in pz if r["dentro"]], [r["crossline"] for r in pz if r["dentro"]], c="red", s=25)
                for r in pz:
                    if r["dentro"]: ax.annotate(r["pozo"], (r["inline"], r["crossline"]), fontsize=8, color="red")
            ax.set_xlabel("inline"); ax.set_ylabel("crossline"); ax.set_title("Poseidon 3D – cobertura y pozos")
            fig.savefig(os.path.join(a.salida, "mapa_poseidon.png"), dpi=150)
            print("  mapa guardado: mapa_poseidon.png")
        except Exception as ex:
            print("  (no se pudo hacer el mapa:", ex, ")")
        return

    pozos = leer_pozos(a.pozos, G, epsg)
    print("\nPozos en la grilla:")
    for r in pozos:
        print(f"  {r['pozo']:18s} inline {r['inline']:5d}  crossline {r['crossline']:5d}  {'dentro' if r['dentro'] else 'FUERA (se omite)'}")
    guardar_pozos(pozos, os.path.join(a.salida, "pozos_en_grilla.csv"))

    dt = geo["dt_ms"]; k0 = int(round((a.tmin - G["t"][0]) / dt)); k1 = int(round((a.tmax - G["t"][0]) / dt)) + 1
    k0 = max(k0, 0); k1 = min(k1, len(G["t"]))
    for vol in a.vols.split(","):
        gv = g if vol == "near_stack" else abrir(vol, a.local)
        S = gv["seismic"]
        if S.shape[:2] != (len(G["il"]), len(G["xl"])):
            print(f"  ATENCION: {vol} tiene otra geometria {S.shape}; se omite."); continue
        for r in [p for p in pozos if p["dentro"]]:
            i0 = max(r["il_idx"] - a.mitad, 0); i1 = min(r["il_idx"] + a.mitad + 1, len(G["il"]))
            j0 = max(r["xl_idx"] - a.mitad, 0); j1 = min(r["xl_idx"] + a.mitad + 1, len(G["xl"]))
            out = os.path.join(a.salida, f"{r['pozo']}_{vol}_il{G['il'][i0]}-{G['il'][i1-1]}_xl{G['xl'][j0]}-{G['xl'][j1-1]}.sgy")
            if os.path.exists(out):
                print(f"  ya existe {os.path.basename(out)}"); continue
            t1 = time.time()
            cubo = np.asarray(S[i0:i1, j0:j1, k0:k1])
            escribir_segy(out, cubo, G["il"][i0:i1], G["xl"][j0:j1], G, i0, j0, dt, float(G["t"][k0]))
            print(f"  {os.path.basename(out)}  {cubo.shape}  {cubo.nbytes/1e6:.0f} MB  ({time.time()-t1:.0f} s)")
    print("\nListo. Archivos en", a.salida)


if __name__ == "__main__":
    main()
