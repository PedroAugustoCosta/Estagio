import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from config_otdr import PASTA_SAIDA, carregar_recorte_com_cache


def executar_cusum(
    P_uW,
    n_calibracao=1200,   # ~1 hora inicial (com intervalo de 3 s)
    warmup=200,          # ~10 min para estabilizar o EWMA
    alpha=0.005,         # constante de tempo ~10 min
    janela_espacial=8,   # ~10,2 m (largura do pulso de 100 ns)
    k=1.5,
    h=15.0,
    congelar_ref_fator=0.4,
):
    T, N_L = P_uW.shape
    n_cal = min(n_calibracao, max(30, T // 3))
    w_up = min(warmup, n_cal // 3)

    P_norm = P_uW - np.median(P_uW, axis=1, keepdims=True)
    kernel = np.ones(janela_espacial, dtype=np.float64) / janela_espacial

    # Fase A: estatísticas normais por posição L
    ref = P_norm[0].astype(np.float64).copy()
    S_cal = np.empty((n_cal, N_L), dtype=np.float64)
    for t in range(n_cal):
        diff = P_norm[t] - ref
        S_cal[t] = np.sqrt(np.convolve(diff ** 2, kernel, mode="same"))
        ref = (1.0 - alpha) * ref + alpha * P_norm[t]

    mu0 = S_cal[w_up:n_cal].mean(axis=0)
    sigma0 = S_cal[w_up:n_cal].std(axis=0) + 1e-9

    # Fase B: monitoramento contínuo
    C = np.zeros((T, N_L), dtype=np.float32)
    ref = P_norm[0].astype(np.float64).copy()
    c_atual = np.zeros(N_L, dtype=np.float64)

    for t in range(T):
        diff = P_norm[t] - ref
        s_t = np.sqrt(np.convolve(diff ** 2, kernel, mode="same"))

        if t >= w_up:
            z_t = (s_t - mu0) / sigma0
            c_atual = np.maximum(0.0, c_atual + (z_t - k))
            C[t] = c_atual

        calmo = c_atual < (h * congelar_ref_fator)
        ref[calmo] = (1.0 - alpha) * ref[calmo] + alpha * P_norm[t, calmo]

    return C, (C > h), mu0, sigma0


def main():
    # Para um teste rápido inicial, mude max_arquivos=3000; None lê as 22 horas inteiras
    P, eixo_L, horarios = carregar_recorte_com_cache(50_000.0, 50_500.0, max_arquivos=None)
    T, N_L = P.shape
    print(f"Matriz carregada: {P.shape}")

    # 1. Calibração nos dados reais normais
    C_normal, alertas_normal, _, _ = executar_cusum(P, k=1.5, h=15.0)
    pico_normal = float(C_normal.max())
    h_sugerido = max(15.0, pico_normal * 1.5)
    print("\n=== TESTE 1: DADOS REAIS NORMAIS ===")
    print(f"Pico máximo de C no dataset normal : {pico_normal:.2f}")
    print(f"Pontos acima de h=15               : {int(alertas_normal.sum())}")
    print(f"Limiar h sugerido (1.5x o pico)    : {h_sugerido:.2f}")

    # 2. Validação com evento sintético em local e instante conhecidos
    P_sim = P.copy()
    t_evento = min(5000, T // 2)
    L_evento_m = 50_200.0
    idx_evento = int(np.argmin(np.abs(eixo_L - L_evento_m)))

    amp_local = float(np.std(P[0, : max(10, N_L // 2)]))
    largura = 12
    i0, i1 = max(0, idx_evento - largura // 2), min(N_L, idx_evento + largura // 2)
    padrao = np.sin(np.linspace(0, 3 * np.pi, i1 - i0)) * (1.2 * amp_local)

    for t in range(t_evento, T):
        rampa = min(1.0, (t - t_evento + 1) / 30.0)
        P_sim[t, i0:i1] += rampa * padrao

    C_sim, alertas_sim, _, _ = executar_cusum(P_sim, k=1.5, h=h_sugerido)
    ts, ls = np.where(alertas_sim)

    print("\n=== TESTE 2: VALIDAÇÃO COM PERTURBAÇÃO SINTÉTICA ===")
    print(f"Evento injetado : {horarios[t_evento]} em L = {eixo_L[idx_evento]:.1f} m")
    if len(ts) > 0:
        t_det, l_det = int(ts[0]), int(ls[0])
        atraso_s = (horarios[t_det] - horarios[t_evento]) / np.timedelta64(1, "s")
        print(f"Evento detectado: {horarios[t_det]} em L = {eixo_L[l_det]:.1f} m (atraso: {atraso_s:.1f} s)")
    else:
        print("Nenhum alerta disparado — aumente a amplitude da perturbação ou revise h.")

    # 3. Gráfico espaço-temporal
    passo = max(1, T // 2000)
    t_num = mdates.date2num(horarios[::passo].astype("O"))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    im = ax1.pcolormesh(t_num, eixo_L, C_sim[::passo].T, shading="auto", cmap="inferno")
    fig.colorbar(im, ax=ax1, label="Índice CUSUM C(t, L)")
    ax1.set_ylabel("Distância L (m)")
    ax1.set_title("Mapa espaço-temporal CUSUM (com perturbação sintética em 50.200 m)")

    ax2.plot(horarios[::passo], C_sim[::passo].max(axis=1), label="Máximo CUSUM na fibra")
    ax2.axhline(h_sugerido, color="red", linestyle="--", label=f"Limiar h={h_sugerido:.1f}")
    ax2.set_ylabel("Max CUSUM")
    ax2.set_xlabel("Hora do dia")
    ax2.legend()
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%d/%m"))

    plt.tight_layout()
    out_img = PASTA_SAIDA / "02_teste_cusum.png"
    plt.savefig(out_img, dpi=200)
    print(f"\nGráfico salvo em: {out_img}")
    plt.show()


if __name__ == "__main__":
    main()