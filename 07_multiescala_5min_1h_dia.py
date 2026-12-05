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
# FIXADO NOS ÚLTIMOS 5 KM ÚTEIS DA FIBRA (45,0 km a 50,15 km)
# ==============================================================================
L_INICIO_M = 45_000.0
L_FIM_M = 50_150.0       # Inclui a ponta final da fibra (~50.115 m)
PISO_INI_M = 55_000.0    # Tara inicial fixa (1ª captura)
PISO_FIM_M = 75_000.0

PASSO = 10               # Lê 1 a cada 10 arquivos (~30 s). Mude para 1 para ler todos
JANELA_CURTA_MIN = 5.0
JANELA_HORA_MIN = 60.0
JANELA_PULSO = 8         # 1 largura do pulso de 100 ns (~10,2 m)
PTS_POR_BLOCO = 8        # ~10,2 m por coluna no gráfico (~500 colunas -> leve e nítido)
VMAX_PCT = 60.0          # Teto da barra de cores (%)


def ler_trecho_uW(caminho, idx_ini, idx_fim, ler_tara=False, idx_piso_ini=0, idx_piso_fim=1):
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

    if JANELA_PULSO > 1:
        kernel = np.ones(JANELA_PULSO, dtype=np.float64) / JANELA_PULSO
        fibra_uW = np.convolve(fibra_uW, kernel, mode="same")

    return fibra_uW, tara_info


def calcular_variacao_pct(traco_atual, traco_ref, ruido_base, W_env=150):
    abs_ref = np.abs(traco_ref)
    w_eff = min(W_env, max(3, abs_ref.size // 4))
    media_local = soma_movel(abs_ref, w_eff) / w_eff
    pad_e = w_eff // 2
    pad_d = abs_ref.size - media_local.size - pad_e
    media_local = np.pad(media_local, (pad_e, pad_d), mode="edge")

    piso_seguro = max(5.0 * ruido_base, 1e-3)
    denom = np.maximum(abs_ref, np.maximum(0.25 * media_local, piso_seguro))
    return 100.0 * np.abs(traco_atual - traco_ref) / denom


def resumir_em_blocos(vetor_k, pts_por_bloco):
    if pts_por_bloco <= 1:
        return vetor_k
    n_blocos = vetor_k.size // pts_por_bloco
    return vetor_k[: n_blocos * pts_por_bloco].reshape(n_blocos, pts_por_bloco).mean(axis=1)


def atualizar_fila(fila, horario, traco_f32, janela_s):
    fila.append((horario, traco_f32))
    while len(fila) > 1 and (horario - fila[1][0]).total_seconds() >= janela_s:
        fila.popleft()
    return fila[0]


def main():
    arquivos_todos = listar_arquivos()
    arquivos = arquivos_todos[::PASSO]
    n_arq = len(arquivos)

    idx_ini = int(L_INICIO_M / DL_M)
    idx_fim = int(L_FIM_M / DL_M)
    idx_piso_ini = int(PISO_INI_M / DL_M)
    idx_piso_fim = int(PISO_FIM_M / DL_M)

    eixo_L_m = np.arange(idx_ini, idx_fim, dtype=np.float64) * DL_M
    n_blocos = eixo_L_m.size // PTS_POR_BLOCO
    eixo_x_km = (
        eixo_L_m[: n_blocos * PTS_POR_BLOCO].reshape(n_blocos, PTS_POR_BLOCO).mean(axis=1) / 1000.0
    )

    print(
        f"Zoom fixo: {eixo_x_km[0]:.2f} km a {eixo_x_km[-1]:.2f} km "
        f"({eixo_L_m.size} amostras -> {n_blocos} colunas de ~{PTS_POR_BLOCO * DL_M:.1f} m)"
    )
    print(f"Processando {n_arq}/{len(arquivos_todos)} arquivos...")

    mapa_5m = np.zeros((n_arq, n_blocos), dtype=np.float32)
    mapa_1h = np.zeros((n_arq, n_blocos), dtype=np.float32)

    horarios = []
    fila_5m = deque()
    fila_1h = deque()

    tara_inicial = None
    ruido_base = 1e-3
    traco_suave = None
    alpha_suave = 0.25

    t0 = time.time()
    for i, caminho in enumerate(arquivos):
        h = extrair_horario(caminho)
        horarios.append(h)

        fibra_uW, tara_info = ler_trecho_uW(
            caminho, idx_ini, idx_fim,
            ler_tara=(tara_inicial is None),
            idx_piso_ini=idx_piso_ini, idx_piso_fim=idx_piso_fim,
        )

        if tara_inicial is None:
            tara_inicial, ruido_base = tara_info

        traco = fibra_uW - tara_inicial

        if traco_suave is None:
            traco_suave = traco.copy()
        else:
            traco_suave = (1.0 - alpha_suave) * traco_suave + alpha_suave * traco

        traco_f32 = traco_suave.astype(np.float32)
        _, ref_5m_f32 = atualizar_fila(fila_5m, h, traco_f32, JANELA_CURTA_MIN * 60.0)
        _, ref_1h_f32 = atualizar_fila(fila_1h, h, traco_f32, JANELA_HORA_MIN * 60.0)

        k_5m = calcular_variacao_pct(traco_suave, ref_5m_f32.astype(np.float64), ruido_base)
        k_1h = calcular_variacao_pct(traco_suave, ref_1h_f32.astype(np.float64), ruido_base)

        mapa_5m[i] = resumir_em_blocos(k_5m, PTS_POR_BLOCO)
        mapa_1h[i] = resumir_em_blocos(k_1h, PTS_POR_BLOCO)

        if (i + 1) % 300 == 0 or (i + 1) == n_arq:
            print(f"Processados {i + 1}/{n_arq} arquivos ({time.time() - t0:.1f} s)")

    # ==========================================================================
    # GRÁFICO DOS ÚLTIMOS 5 KM (X = KM | Y = HORA DO DIA)
    # ==========================================================================
    t_num = mdates.date2num(horarios)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5), sharey=True, constrained_layout=True)

    im1 = ax1.pcolormesh(eixo_x_km, t_num, mapa_5m, shading="auto", cmap="inferno", vmin=0, vmax=VMAX_PCT)
    im2 = ax2.pcolormesh(eixo_x_km, t_num, mapa_1h, shading="auto", cmap="inferno", vmin=0, vmax=VMAX_PCT)

    ax1.set_title("Últimos 5 km — Janela de 5 min (mudanças rápidas)", fontsize=12)
    ax2.set_title("Últimos 5 km — Janela de 60 min (mudanças em 1 hora)", fontsize=12)

    for ax in (ax1, ax2):
        ax.set_xlabel("Distância na fibra (km)", fontsize=11)
        ax.set_xlim(L_INICIO_M / 1000.0, L_FIM_M / 1000.0)
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.xaxis.set_minor_locator(MultipleLocator(0.2))
        ax.grid(which="major", color="white", alpha=0.22, linestyle="--", linewidth=0.6)
        ax.axvline(50.115, color="cyan", linestyle="--", linewidth=0.9, alpha=0.7)

    ax1.set_ylabel("Hora do dia", fontsize=11)
    ax1.yaxis_date()
    ax1.yaxis.set_major_formatter(mdates.DateFormatter("%H:%M  (%d/%m)"))
    ax1.yaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax1.yaxis.set_minor_locator(mdates.MinuteLocator(interval=30))

    cbar = fig.colorbar(im2, ax=[ax1, ax2], extend="max", pad=0.02, aspect=35)
    cbar.set_label("Variação percentual k (%)", fontsize=11)
    cbar.ax.axhline(30.0, color="cyan", linewidth=2.0)
    cbar.ax.text(
        1.15, 30.0, "30%", color="cyan", fontweight="bold",
        va="center", ha="left", transform=cbar.ax.get_yaxis_transform(),
        bbox=dict(facecolor="#111111", edgecolor="none", pad=1.5),
    )

    img_out = PASTA_SAIDA / "09_zoom_ultimos_5km.png"
    plt.savefig(img_out, dpi=220)
    print(f"Gráfico salvo em: {img_out}")
    plt.show()


if __name__ == "__main__":
    main()