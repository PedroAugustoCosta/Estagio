import argparse
import time
from collections import deque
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


def calcular_variacao_pct(traco_atual, traco_ref, ruido_base, W_env=150):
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


def extrair_picos_locais(fibra_raw_uW, W_base=150):
    """Isola a altura dos máximos acima do fundo local (~190 m)."""
    w_eff = min(W_base, max(5, fibra_raw_uW.size // 4))
    fundo_local = soma_movel(fibra_raw_uW, w_eff) / w_eff
    pad_e = w_eff // 2
    pad_d = fibra_raw_uW.size - fundo_local.size - pad_e
    fundo_local = np.pad(fundo_local, (pad_e, pad_d), mode="edge")
    return np.maximum(0.0, fibra_raw_uW - fundo_local)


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
    passo=10,
    janela_curta_min=5.0,
    janela_hora_min=60.0,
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
    print(f"Processando {n_arq}/{len(arquivos_todos)} arquivos (passo={passo})...")

    mapa_max_cru = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_max_suave_raw = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_5m = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_1h = np.zeros((n_arq, n_blocos), dtype=np.float32)

    horarios = []
    fila_5m = deque()
    fila_1h = deque()

    tara_inicial = None
    ruido_base = 1e-3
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
            tara_inicial, ruido_base = tara_info

        # 1a) Máximos locais SEM suavização
        excesso_picos = extrair_picos_locais(fibra_raw_uW)
        mapa_max_cru[i] = resumir_blocos(excesso_picos, pts_por_bloco, modo="max")

        # 1b) Máximos locais COM suavização temporal leve (meio-termo)
        if picos_suaves is None:
            picos_suaves = excesso_picos.copy()
        else:
            picos_suaves = (1.0 - alpha_max) * picos_suaves + alpha_max * excesso_picos
        mapa_max_suave_raw[i] = resumir_blocos(picos_suaves, pts_por_bloco, modo="max")

        # 2) Variações percentuais (5 min e 60 min)
        fibra_pulso = np.convolve(fibra_raw_uW, kernel_pulso, mode="same")
        traco = fibra_pulso - tara_inicial

        if traco_suave is None:
            traco_suave = traco.copy()
        else:
            traco_suave = (1.0 - alpha_suave) * traco_suave + alpha_suave * traco

        traco_f32 = traco_suave.astype(np.float32)
        _, ref_5m_f32 = atualizar_fila(fila_5m, h, traco_f32, janela_curta_min * 60.0)
        _, ref_1h_f32 = atualizar_fila(fila_1h, h, traco_f32, janela_hora_min * 60.0)

        k_5m = calcular_variacao_pct(traco_suave, ref_5m_f32.astype(np.float64), ruido_base)
        k_1h = calcular_variacao_pct(traco_suave, ref_1h_f32.astype(np.float64), ruido_base)

        mapa_5m[i] = resumir_blocos(k_5m, pts_por_bloco, modo="mean")
        mapa_1h[i] = resumir_blocos(k_1h, pts_por_bloco, modo="mean")

        if (i + 1) % 300 == 0 or (i + 1) == n_arq:
            print(f"Processados {i + 1}/{n_arq} arquivos ({time.time() - t0:.1f} s)")

    # Normalização pela envoltória suave (~2,5 km) — cada mapa usa sua própria referência
    n_ref = min(15, n_arq)
    w_env = max(3, min(25, n_blocos // 5))
    pad_e = w_env // 2
    pad_d = n_blocos - (n_blocos - w_env + 1) - pad_e

    def calcular_envoltoria(mat_raw):
        ref = np.median(mat_raw[:n_ref], axis=0).astype(np.float64)
        env = soma_movel(ref, w_env) / w_env
        env = np.pad(env, (pad_e, pad_d), mode="edge")
        return np.maximum(env, max(3.0 * ruido_base, 1e-4))

    env_cru = calcular_envoltoria(mapa_max_cru)
    env_suave = calcular_envoltoria(mapa_max_suave_raw)

    mapa_max_cru_rel = mapa_max_cru / env_cru[None, :]
    mapa_max_suave_rel = suavizar_2d(
        mapa_max_suave_raw / env_suave[None, :], k_tempo=suav_tempo, k_dist=suav_dist
    )

    vmax_cru = float(np.percentile(mapa_max_cru_rel, 98.5))
    vmax_suave = float(np.percentile(mapa_max_suave_rel, 98.5))

    t_num = mdates.date2num(horarios)
    sufixo_km = f"{l_ini_km:.1f}a{l_fim_km:.1f}km"

    # ==========================================================================
    # ARQUIVO 1: MÁXIMOS LOCAIS (SEM SUAVIZAÇÃO vs. COM SUAVIZAÇÃO MEIO-TERMO)
    # ==========================================================================
    fig1, (ax_m1, ax_m2) = plt.subplots(
        1, 2, figsize=(16, 7.5), sharey=True, constrained_layout=True
    )

    im_m1 = ax_m1.pcolormesh(
        eixo_x_km, t_num, mapa_max_cru_rel, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax_cru
    )
    im_m2 = ax_m2.pcolormesh(
        eixo_x_km, t_num, mapa_max_suave_rel, shading="gouraud", cmap="viridis", vmin=0.0, vmax=vmax_suave
    )
    ax_m1.set_title("Máximos locais — SEM suavização\n(normalizados pela atenuação)", fontsize=12)
    ax_m2.set_title("Máximos locais — COM suavização (meio-termo)\n(normalizados pela atenuação)", fontsize=12)

    configurar_eixos_comuns((ax_m1, ax_m2), l_ini_km, l_fim_km)

    cbar_m1 = fig1.colorbar(im_m1, ax=ax_m1, extend="max", pad=0.015, aspect=35)
    cbar_m1.set_label("Intensidade relativa (× envoltória)", fontsize=10)
    cbar_m2 = fig1.colorbar(im_m2, ax=ax_m2, extend="max", pad=0.015, aspect=35)
    cbar_m2.set_label("Intensidade relativa (× envoltória)", fontsize=10)

    img_max = PASTA_SAIDA / f"10_maximos_{sufixo_km}.png"
    fig1.savefig(img_max, dpi=220)
    print(f"Gráfico de máximos salvo em  : {img_max}")

    # ==========================================================================
    # ARQUIVO 2: VARIAÇÕES PERCENTUAIS (5 MIN vs. 60 MIN)
    # ==========================================================================
    fig2, (ax_v1, ax_v2) = plt.subplots(
        1, 2, figsize=(16, 7.5), sharey=True, constrained_layout=True
    )

    ax_v1.pcolormesh(
        eixo_x_km, t_num, mapa_5m, shading="gouraud", cmap="inferno", vmin=0, vmax=vmax_pct
    )
    im_v2 = ax_v2.pcolormesh(
        eixo_x_km, t_num, mapa_1h, shading="gouraud", cmap="inferno", vmin=0, vmax=vmax_pct
    )
    ax_v1.set_title(f"Variação percentual — {janela_curta_min:.0f} min (alterações rápidas)", fontsize=12)
    ax_v2.set_title(f"Variação percentual — {janela_hora_min:.0f} min (alterações na última hora)", fontsize=12)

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

    img_var = PASTA_SAIDA / f"10_variacoes_{sufixo_km}.png"
    fig2.savefig(img_var, dpi=220)
    print(f"Gráfico de variações salvo em: {img_var}")

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Salva separadamente: Máximos (sem/com suavização) e Variações (5 min/60 min)")
    parser.add_argument("--l-ini", type=float, default=0.05, help="Distância inicial em km (padrão: 0.05)")
    parser.add_argument("--l-fim", type=float, default=50.10, help="Distância final em km (padrão: 50.10)")
    parser.add_argument("--passo", type=int, default=10, help="Lê 1 a cada N arquivos (10 ≈ 30 s; 1 = todos)")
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