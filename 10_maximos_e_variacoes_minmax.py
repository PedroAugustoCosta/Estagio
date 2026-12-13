import argparse
import time
from collections import deque
import matplotlib
matplotlib.use("Agg")  # Salva diretamente em disco sem abrir janelas
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator
from config_otdr import (
    A_CAL,
    B_CAL,
    DL_M,
    PASTA_SAIDA,
    extrair_horario,
    listar_arquivos,
    soma_movel,
)

# ==============================================================================
# PARÂMETROS DA FIBRA INTEIRA
# ==============================================================================
PISO_INI_M = 55_000.0    # Referência inicial fixa (tara da 1ª captura)
PISO_FIM_M = 75_000.0
JANELA_PULSO = 8         # 1 largura do pulso de 100 ns (~10,2 m)


def ler_fibra_bruta_uW(caminho, idx_ini, idx_fim, ler_tara=False, idx_piso_ini=0, idx_piso_fim=1):
    """Lê a fibra útil em uW sem suavização (preserva a crista dos máximos)."""
    with np.load(caminho, mmap_mode="r") as npz:
        arr = npz["dados"]
        if arr.ndim == 2:
            fibra_adc = arr[:, idx_ini:idx_fim].mean(axis=0)
            piso_adc = arr[:, idx_piso_ini:idx_piso_fim].mean(axis=0) if ler_tara else None
        else:
            fibra_adc = arr[idx_ini:idx_fim]
            piso_adc = arr[idx_piso_ini:idx_piso_fim] if ler_tara else None

        fibra_uW = A_CAL * np.asarray(fibra_adc, dtype=np.float64) + B_CAL
        tara_info = None
        if ler_tara and piso_adc is not None:
            piso_uW = A_CAL * np.asarray(piso_adc, dtype=np.float64) + B_CAL
            tara_info = (float(np.median(piso_uW)), float(np.std(piso_uW)))

    return fibra_uW, tara_info


def reduzir_tempo_para_plot(mat, t_num, max_linhas=2000, modo="mean"):
    """Agrupa linhas no tempo apenas para plotagem (evita estouro de RAM)."""
    n_linhas = mat.shape[0]
    if n_linhas <= max_linhas:
        return mat, t_num
    fator = int(np.ceil(n_linhas / max_linhas))
    n_blocos = n_linhas // fator
    mat_corte = mat[: n_blocos * fator].reshape(n_blocos, fator, mat.shape[1])
    t_corte = t_num[: n_blocos * fator].reshape(n_blocos, fator).mean(axis=1)
    if modo == "max":
        return mat_corte.max(axis=1), t_corte
    return mat_corte.mean(axis=1), t_corte


def normalizar_minmax(vetor, eps=1e-12):
    """Normaliza o vetor para [0, 1]: Si = (Sn - min(Sn)) / (max(Sn) - min(Sn))."""
    vetor = np.asarray(vetor, dtype=np.float64)
    v_min = float(np.min(vetor))
    v_max = float(np.max(vetor))
    amp = v_max - v_min
    if amp < eps:
        return np.zeros_like(vetor)
    return (vetor - v_min) / amp


def calcular_variacao_pct(traco_atual, traco_ref, ruido_base=1e-3, W_env=150):
    """Calcula a variação percentual k% entre o instante t e a referência da janela."""
    abs_ref = np.abs(traco_ref)
    w_eff = min(W_env, max(3, abs_ref.size // 4))
    media_local = soma_movel(abs_ref, w_eff) / w_eff
    pad_e = w_eff // 2
    pad_d = abs_ref.size - media_local.size - pad_e
    media_local = np.pad(media_local, (pad_e, pad_d), mode="edge")

    piso_seguro = max(5.0 * ruido_base, 1e-3)
    denom = np.maximum(abs_ref, np.maximum(0.25 * media_local, piso_seguro))
    return 100.0 * np.abs(traco_atual - traco_ref) / denom


def extrair_picos_locais(fibra_norm, W_base=150):
    """Isola a altura dos máximos normalizados acima do fundo local (~190 m)."""
    w_eff = min(W_base, max(5, fibra_norm.size // 4))
    fundo_local = soma_movel(fibra_norm, w_eff) / w_eff
    pad_e = w_eff // 2
    pad_d = fibra_norm.size - fundo_local.size - pad_e
    fundo_local = np.pad(fundo_local, (pad_e, pad_d), mode="edge")
    return np.maximum(0.0, fibra_norm - fundo_local)


def suavizar_2d(mat, k_tempo=3, k_dist=1):
    """Filtro 2D suave em sino (NumPy puro) para remover o granulado preservando bordas."""
    out = mat.astype(np.float64, copy=True)

    if k_tempo > 1 and out.shape[0] >= k_tempo:
        ker = np.hanning(k_tempo + 2)[1:-1]
        ker /= ker.sum()
        pad_e = k_tempo // 2
        pad_d = k_tempo - 1 - pad_e
        padded = np.pad(out, ((pad_e, pad_d), (0, 0)), mode="edge")
        res = np.zeros_like(out)
        for j, w in enumerate(ker):
            res += w * padded[j : j + out.shape[0], :]
        out = res

    if k_dist > 1 and out.shape[1] >= k_dist:
        ker = np.hanning(k_dist + 2)[1:-1]
        ker /= ker.sum()
        pad_e = k_dist // 2
        pad_d = k_dist - 1 - pad_e
        padded = np.pad(out, ((0, 0), (pad_e, pad_d)), mode="edge")
        res = np.zeros_like(out)
        for j, w in enumerate(ker):
            res += w * padded[:, j : j + out.shape[1]]
        out = res

    return out.astype(np.float32)


def resumir_blocos(vetor, pts_por_bloco, modo="mean"):
    if pts_por_bloco <= 1:
        return vetor
    n_blocos = vetor.size // pts_por_bloco
    matriz = vetor[: n_blocos * pts_por_bloco].reshape(n_blocos, pts_por_bloco)
    return matriz.max(axis=1) if modo == "max" else matriz.mean(axis=1)


def atualizar_fila(fila, horario, traco_f32, janela_s):
    fila.append((horario, traco_f32))
    while len(fila) > 1 and (horario - fila[1][0]).total_seconds() >= janela_s:
        fila.popleft()
    return fila[0]


def configurar_eixos_comuns(axes, l_ini_km, l_fim_km):
    span_km = l_fim_km - l_ini_km
    if span_km > 20:
        major, minor = 5.0, 1.0
    elif span_km > 8:
        major, minor = 2.0, 0.5
    elif span_km > 2:
        major, minor = 1.0, 0.2
    else:
        major, minor = 0.2, 0.05

    for ax in axes:
        ax.set_xlabel("Distância na fibra (km)", fontsize=11)
        ax.set_xlim(l_ini_km, l_fim_km)
        ax.xaxis.set_major_locator(MultipleLocator(major))
        ax.xaxis.set_minor_locator(MultipleLocator(minor))
        ax.grid(which="major", color="white", alpha=0.22, linestyle="--", linewidth=0.6)

    axes[0].set_ylabel("Hora do dia", fontsize=11)
    axes[0].yaxis_date()
    axes[0].yaxis.set_major_formatter(mdates.DateFormatter("%H:%M  (%d/%m)"))
    axes[0].yaxis.set_major_locator(mdates.HourLocator(interval=2))
    axes[0].yaxis.set_minor_locator(mdates.MinuteLocator(interval=30))


def main(
    l_ini_km=0.05,
    l_fim_km=50.10,
    passo=1,
    janela_rapida_s=10.0,
    janela_media_min=5.0,
    alpha_suave=0.25,
    alpha_max=0.35,
    suav_tempo=3,
    suav_dist=1,
    vmax_pct=60.0,
):
    arquivos_todos = listar_arquivos()
    arquivos = arquivos_todos[::passo]
    n_arq = len(arquivos)

    idx_ini = max(0, int((l_ini_km * 1000.0) / DL_M))
    idx_fim = int((l_fim_km * 1000.0) / DL_M)
    idx_piso_ini = int(PISO_INI_M / DL_M)
    idx_piso_fim = int(PISO_FIM_M / DL_M)

    eixo_L = np.arange(idx_ini, idx_fim, dtype=np.float64) * DL_M
    pts_por_bloco = max(1, eixo_L.size // 500)
    if pts_por_bloco == 1:
        n_blocos = eixo_L.size
        eixo_x_km = eixo_L / 1000.0
    else:
        n_blocos = eixo_L.size // pts_por_bloco
        eixo_x_km = (
            eixo_L[: n_blocos * pts_por_bloco].reshape(n_blocos, pts_por_bloco).mean(axis=1) / 1000.0
        )

    print(
        f"Trecho: {l_ini_km:.2f} a {l_fim_km:.2f} km ({eixo_L.size} amostras -> "
        f"{n_blocos} colunas de ~{pts_por_bloco * DL_M:.1f} m)"
    )
    print(
        f"Processando {n_arq}/{len(arquivos_todos)} arquivos (passo={passo}) | "
        f"Normalização Min-Max | Janelas: {janela_rapida_s:.0f} s e {janela_media_min:.0f} min"
    )

    mapa_max_cru = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_max_suave_raw = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_10s = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_5m = np.zeros((n_arq, n_blocos), dtype=np.float32)

    horarios = []
    fila_10s = deque()
    fila_5m = deque()

    tara_inicial = None
    traco_suave = None
    picos_suaves = None
    kernel_pulso = np.ones(JANELA_PULSO, dtype=np.float64) / JANELA_PULSO

    t0 = time.time()
    for i, caminho in enumerate(arquivos):
        h = extrair_horario(caminho)
        horarios.append(h)

        fibra_raw_uW, tara_info = ler_fibra_bruta_uW(
            caminho, idx_ini, idx_fim,
            ler_tara=(tara_inicial is None),
            idx_piso_ini=idx_piso_ini, idx_piso_fim=idx_piso_fim,
        )

        if tara_inicial is None:
            tara_inicial = tara_info[0]

        # 1) Remove a tara inicial e normaliza com Si = (Sn - min) / (max - min)
        fibra_util = np.maximum(0.0, fibra_raw_uW - tara_inicial)
        fibra_norm = normalizar_minmax(fibra_util)

        # 2a) Máximos locais SEM suavização
        excesso_picos = extrair_picos_locais(fibra_norm)
        mapa_max_cru[i] = resumir_blocos(excesso_picos, pts_por_bloco, modo="max")

        # 2b) Máximos locais COM suavização temporal leve
        if picos_suaves is None:
            picos_suaves = excesso_picos.copy()
        else:
            picos_suaves = (1.0 - alpha_max) * picos_suaves + alpha_max * excesso_picos
        mapa_max_suave_raw[i] = resumir_blocos(picos_suaves, pts_por_bloco, modo="max")

        # 3) Variações percentuais (10 s e 5 min) com normalização Min-Max em cada janela
        traco = np.convolve(fibra_norm, kernel_pulso, mode="same")

        if traco_suave is None:
            traco_suave = traco.copy()
        else:
            traco_suave = (1.0 - alpha_suave) * traco_suave + alpha_suave * traco

        traco_atual_norm = normalizar_minmax(traco_suave)
        traco_f32 = traco_atual_norm.astype(np.float32)

        _, ref_10s_f32 = atualizar_fila(fila_10s, h, traco_f32, janela_rapida_s)
        _, ref_5m_f32 = atualizar_fila(fila_5m, h, traco_f32, janela_media_min * 60.0)

        ref_10s_norm = normalizar_minmax(ref_10s_f32)
        ref_5m_norm = normalizar_minmax(ref_5m_f32)

        k_10s = calcular_variacao_pct(traco_atual_norm, ref_10s_norm, ruido_base=1e-3)
        k_5m = calcular_variacao_pct(traco_atual_norm, ref_5m_norm, ruido_base=1e-3)

        mapa_10s[i] = resumir_blocos(k_10s, pts_por_bloco, modo="mean")
        mapa_5m[i] = resumir_blocos(k_5m, pts_por_bloco, modo="mean")

        if (i + 1) % 300 == 0 or (i + 1) == n_arq:
            print(f"Processados {i + 1}/{n_arq} arquivos ({time.time() - t0:.1f} s)")

    fila_10s.clear()
    fila_5m.clear()

    t_num = mdates.date2num(horarios)
    sufixo_km = f"{l_ini_km:.1f}a{l_fim_km:.1f}km"

    mapa_max_cru, t_plot = reduzir_tempo_para_plot(mapa_max_cru, t_num, max_linhas=2000, modo="max")
    mapa_max_suave_raw, _ = reduzir_tempo_para_plot(mapa_max_suave_raw, t_num, max_linhas=2000, modo="max")
    mapa_10s, _ = reduzir_tempo_para_plot(mapa_10s, t_num, max_linhas=2000, modo="mean")
    mapa_5m, _ = reduzir_tempo_para_plot(mapa_5m, t_num, max_linhas=2000, modo="mean")

    mapa_max_suave = suavizar_2d(mapa_max_suave_raw, k_tempo=suav_tempo, k_dist=suav_dist)

    vmax_cru = float(np.percentile(mapa_max_cru, 98.5))
    vmax_suave = float(np.percentile(mapa_max_suave, 98.5))

    extent = [
        float(eixo_x_km[0]),
        float(eixo_x_km[-1]),
        float(t_plot[0]),
        float(t_plot[-1]),
    ]

    # ==========================================================================
    # ARQUIVO 1: MÁXIMOS LOCAIS (NORMALIZAÇÃO MIN-MAX)
    # ==========================================================================
    fig1, (ax_m1, ax_m2) = plt.subplots(
        1, 2, figsize=(16, 7.5), sharey=True, constrained_layout=True
    )

    im_m1 = ax_m1.imshow(
        mapa_max_cru,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax_cru,
    )
    im_m2 = ax_m2.imshow(
        mapa_max_suave,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="bilinear",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax_suave,
    )
    ax_m1.set_title("Máximos locais — SEM suavização\n(normalização Min-Max)", fontsize=12)
    ax_m2.set_title("Máximos locais — COM suavização (meio-termo)\n(normalização Min-Max)", fontsize=12)

    configurar_eixos_comuns((ax_m1, ax_m2), l_ini_km, l_fim_km)

    cbar_m1 = fig1.colorbar(im_m1, ax=ax_m1, extend="max", pad=0.015, aspect=35)
    cbar_m1.set_label("Intensidade normalizada [0, 1] (Min-Max)", fontsize=10)
    cbar_m2 = fig1.colorbar(im_m2, ax=ax_m2, extend="max", pad=0.015, aspect=35)
    cbar_m2.set_label("Intensidade normalizada [0, 1] (Min-Max)", fontsize=10)

    img_max = PASTA_SAIDA / f"10_minmax_maximos_{sufixo_km}.png"
    fig1.savefig(img_max, dpi=220)
    plt.close(fig1)
    print(f"Gráfico de máximos salvo em  : {img_max}")

    # ==========================================================================
    # ARQUIVO 2: VARIAÇÕES PERCENTUAIS (10 SEGUNDOS vs. 5 MINUTOS)
    # ==========================================================================
    fig2, (ax_v1, ax_v2) = plt.subplots(
        1, 2, figsize=(16, 7.5), sharey=True, constrained_layout=True
    )

    ax_v1.imshow(
        mapa_10s,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="bilinear",
        cmap="inferno",
        vmin=0,
        vmax=vmax_pct,
    )
    im_v2 = ax_v2.imshow(
        mapa_5m,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="bilinear",
        cmap="inferno",
        vmin=0,
        vmax=vmax_pct,
    )
    ax_v1.set_title(
        f"Variação percentual — {janela_rapida_s:.0f} s (normalização Min-Max)", fontsize=12
    )
    ax_v2.set_title(
        f"Variação percentual — {janela_media_min:.0f} min (normalização Min-Max)", fontsize=12
    )

    configurar_eixos_comuns((ax_v1, ax_v2), l_ini_km, l_fim_km)
    cbar_v = fig2.colorbar(im_v2, ax=[ax_v1, ax_v2], extend="max", pad=0.015, aspect=35)
    cbar_v.set_label("Variação percentual k (%)", fontsize=11)
    if vmax_pct >= 30.0:
        cbar_v.ax.axhline(30.0, color="cyan", linewidth=2.0)
        cbar_v.ax.text(
            1.15, 30.0, "30%", color="cyan", fontweight="bold",
            va="center", ha="left", transform=cbar_v.ax.get_yaxis_transform(),
            bbox=dict(facecolor="#111111", edgecolor="none", pad=1.5),
        )

    img_var = PASTA_SAIDA / f"10_minmax_variacoes_10s_5min_{sufixo_km}.png"
    fig2.savefig(img_var, dpi=220)
    plt.close(fig2)
    print(f"Gráfico de variações salvo em: {img_var}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Máximos e Variações (10 s / 5 min) com normalização Min-Max"
    )
    parser.add_argument("--l-ini", type=float, default=0.05, help="Distância inicial em km (padrão: 0.05)")
    parser.add_argument("--l-fim", type=float, default=50.10, help="Distância final em km (padrão: 50.10)")
    parser.add_argument("--passo", type=int, default=1, help="Lê 1 a cada N arquivos (1 ≈ 3 s; 3 ≈ 9 s)")
    parser.add_argument("--suav-tempo", type=int, default=3, help="Suavização temporal nos máximos (padrão: 3)")
    parser.add_argument("--suav-dist", type=int, default=1, help="Suavização espacial nos máximos (padrão: 1)")
    parser.add_argument("--vmax", type=float, default=60.0, help="Teto da escala de cor das variações (%)")
    args = parser.parse_args()

    main(
        l_ini_km=args.l_ini,
        l_fim_km=args.l_fim,
        passo=args.passo,
        suav_tempo=args.suav_tempo,
        suav_dist=args.suav_dist,
        vmax_pct=args.vmax,
    )