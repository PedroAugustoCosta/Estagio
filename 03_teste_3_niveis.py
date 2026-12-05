import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap
from config_otdr import (
    PASTA_SAIDA,
    carregar_recorte_com_cache,
    divergencia_estrutural_pct,
)


def monitorar_estados_fibra(
    P_uW,
    eixo_L,
    horarios,
    n_inicial=20,
    W_espacial=24,         # ~30 m (3 larguras do pulso de 100 ns)
    K_suavizacao=10,       # ~30 s de média temporal
    lim_n1_pct=12.0,
    lim_n2_osc_pct=10.0,
    lim_n3_perm_pct=35.0,
    persistencia_n3=10,
    fracao_global_max=0.40,
):
    T, N_L = P_uW.shape
    P_norm = P_uW - np.median(P_uW, axis=1, keepdims=True)

    ruido_std = np.median(np.std(np.diff(P_norm[:n_inicial], axis=0), axis=0)) / np.sqrt(2.0)
    lam = W_espacial * ((2.5 * ruido_std) ** 2) + 1e-9
    B0 = np.median(P_norm[:n_inicial], axis=0)

    cs_t = np.cumsum(P_norm, axis=0, dtype=np.float64)
    P_suave = np.empty_like(P_norm, dtype=np.float64)
    for t in range(T):
        t0 = max(0, t - K_suavizacao + 1)
        soma = cs_t[t] - (cs_t[t0 - 1] if t0 > 0 else 0.0)
        P_suave[t] = soma / (t - t0 + 1)

    M_perm = divergencia_estrutural_pct(P_suave, B0, W=W_espacial, lam=lam)
    M_osc = divergencia_estrutural_pct(P_norm, P_suave, W=W_espacial, lam=lam)

    nivel = np.zeros((T, N_L), dtype=np.int8)
    cont_n3 = np.zeros(N_L, dtype=np.int32)
    eventos = []
    ultimo_nivel = 0

    for t in range(n_inicial, T):
        frac_afetada = float(np.mean(M_perm[t] >= lim_n1_pct))
        eh_global = frac_afetada > fracao_global_max

        mask_n1 = (M_perm[t] >= lim_n1_pct) & (M_osc[t] < lim_n2_osc_pct)
        nivel[t, mask_n1] = 1

        mask_n2 = M_osc[t] >= lim_n2_osc_pct
        nivel[t, mask_n2] = 2

        cand_n3 = (M_perm[t] >= lim_n3_perm_pct) & (not eh_global)
        cont_n3 = np.where(cand_n3, cont_n3 + 1, 0)
        mask_n3 = cont_n3 >= persistencia_n3
        nivel[t, mask_n3] = 3

        nivel_atual = int(nivel[t].max())
        if nivel_atual > 0 and nivel_atual != ultimo_nivel:
            if nivel_atual == 3:
                idx = int(np.argmax(M_perm[t] * mask_n3))
                msg = f"[NÍVEL 3 - CRÍTICO] Mudança física {M_perm[t, idx]:.1f}% em L={eixo_L[idx]:.1f} m às {horarios[t]}"
            elif nivel_atual == 2:
                idx = int(np.argmax(M_osc[t]))
                msg = f"[NÍVEL 2 - ATENÇÃO] Oscilação {M_osc[t, idx]:.1f}% em L={eixo_L[idx]:.1f} m às {horarios[t]}"
            else:
                idx = int(np.argmax(M_perm[t]))
                escopo = "global (térmica)" if eh_global else "gradual"
                msg = f"[NÍVEL 1 - INFO] Alteração {escopo} {M_perm[t, idx]:.1f}% em L={eixo_L[idx]:.1f} m às {horarios[t]}"
            eventos.append(msg)
            ultimo_nivel = nivel_atual
        elif nivel_atual == 0:
            ultimo_nivel = 0

    return nivel, M_perm, M_osc, eventos


def main():
    P, eixo_L, horarios = carregar_recorte_com_cache(50_000.0, 50_500.0, max_arquivos=None)

    # 1. Medição natural nos dados reais (sem simulação)
    _, M_perm_real, M_osc_real, ev_real = monitorar_estados_fibra(P, eixo_L, horarios)
    print("=== COMPORTAMENTO REAL DA FIBRA (22 HORAS) ===")
    print(f"M_perm real -> mediana: {np.median(M_perm_real):.2f}% | P99: {np.percentile(M_perm_real, 99):.2f}% | máx: {M_perm_real.max():.2f}%")
    print(f"M_osc  real -> mediana: {np.median(M_osc_real):.2f}% | P99: {np.percentile(M_osc_real, 99):.2f}% | máx: {M_osc_real.max():.2f}%")
    print(f"Transições registradas no real: {len(ev_real)}")

    # 2. Simulação dos 3 cenários sobre as primeiras 600 capturas (~30 min)
    n_sim = min(600, P.shape[0])
    P_sim = P[:n_sim].copy()
    h_sim = horarios[:n_sim]
    amp_ref = float(np.std(P_sim[0, : min(200, P_sim.shape[1])]))

    # Cenário 1: Deriva térmica gradual na fibra inteira
    for t in range(100, n_sim):
        fator = min(1.0, (t - 100) / 250.0)
        P_sim[t] += fator * 0.35 * amp_ref * np.sin(np.linspace(0, 6 * np.pi, P_sim.shape[1]))

    # Cenário 2: Carro / perturbação periódica em L = 50.100 m
    idx_carro = int(np.argmin(np.abs(eixo_L - 50_100.0)))
    for t in range(240, min(310, n_sim)):
        osc = np.sin(2 * np.pi * (t - 240) / 4.0)
        P_sim[t, idx_carro - 12 : idx_carro + 12] += osc * 1.2 * amp_ref * np.hanning(24)

    # Cenário 3: Deslocamento físico permanente em L = 50.220 m
    idx_desl = int(np.argmin(np.abs(eixo_L - 50_220.0)))
    rng = np.random.default_rng(42)
    novo_perfil = rng.normal(0, 1.5 * amp_ref, size=24) * np.hanning(24)
    for t in range(420, n_sim):
        rampa = min(1.0, (t - 420 + 1) / 15.0)
        P_sim[t, idx_desl - 12 : idx_desl + 12] += rampa * novo_perfil

    nivel, M_perm, M_osc, eventos = monitorar_estados_fibra(P_sim, eixo_L, h_sim)
    print("\n=== LOG DE NOTIFICAÇÕES (SIMULAÇÃO 3 NÍVEIS) ===")
    for msg in eventos:
        print(msg)

    # 3. Gráfico dos 3 níveis
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    t_num = mdates.date2num(h_sim.astype("O"))
    cmap_niveis = ListedColormap(["#1b1b2f", "#f4d35e", "#ee964b", "#d62828"])

    im = ax1.pcolormesh(t_num, eixo_L, nivel.T, shading="auto", cmap=cmap_niveis, vmin=-0.5, vmax=3.5)
    cbar = fig.colorbar(im, ax=ax1, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["Normal", "Nível 1\n(Gradual)", "Nível 2\n(Oscilação)", "Nível 3\n(Física)"])
    ax1.set_ylabel("Distância L (m)")
    ax1.set_title("Classificação de estado da fibra em 3 níveis de urgência")

    ax2.plot(h_sim, M_perm.max(axis=1), label="Mudança permanente máx. (%)")
    ax2.plot(h_sim, M_osc.max(axis=1), label="Oscilação curta máx. (%)", alpha=0.8)
    ax2.axhline(12, color="#f4d35e", linestyle="--", label="Nível 1 (12%)")
    ax2.axhline(35, color="#d62828", linestyle="--", label="Nível 3 (35%)")
    ax2.set_ylabel("Alteração (%)")
    ax2.set_xlabel("Hora")
    ax2.legend(ncol=2, fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    plt.tight_layout()
    out_img = PASTA_SAIDA / "03_teste_3_niveis.png"
    plt.savefig(out_img, dpi=200)
    print(f"\nGráfico salvo em: {out_img}")
    plt.show()


if __name__ == "__main__":
    main()