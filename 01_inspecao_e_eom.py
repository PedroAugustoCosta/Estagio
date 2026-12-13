import argparse
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from config_otdr import (
    DL_M,
    PASTA_SAIDA,
    extrair_horario,
    ler_npz_seguro,
    listar_arquivos,
)


def main(l_zoom1_ini=49_000.0, l_zoom1_fim=50_300.0, l_zoom2_ini=50_000.0, l_zoom2_fim=50_160.0):
    arquivos = listar_arquivos()
    horarios = [extrair_horario(f) for f in arquivos]

    # Seleciona as mesmas capturas de referência (14:00 e 04:00 do dia seguinte)
    dia_ini = horarios[0].date()
    alvo_tarde = datetime(dia_ini.year, dia_ini.month, dia_ini.day, 14, 0, 0)
    alvo_madrug = datetime.fromtimestamp(alvo_tarde.timestamp() + 14 * 3600)

    idx_tarde = int(np.argmin([abs((h - alvo_tarde).total_seconds()) for h in horarios]))
    idx_madrug = int(np.argmin([abs((h - alvo_madrug).total_seconds()) for h in horarios]))

    traco_tarde = ler_npz_seguro(arquivos[idx_tarde], converter_uW=True)
    traco_madrug = ler_npz_seguro(arquivos[idx_madrug], converter_uW=True)

    n_comum = min(traco_tarde.size, traco_madrug.size)
    traco_tarde = traco_tarde[:n_comum]
    traco_madrug = traco_madrug[:n_comum]
    eixo_L = np.arange(n_comum, dtype=np.float64) * DL_M

    # Calcula o piso morto (50.300 a 55.000 m) e alinha as duas curvas em 0 uW
    mask_piso = (eixo_L >= 50_300.0) & (eixo_L <= min(55_000.0, float(eixo_L[-1])))
    piso_tarde = float(np.median(traco_tarde[mask_piso]))
    ruido_tarde = float(np.std(traco_tarde[mask_piso]))
    piso_madrug = float(np.median(traco_madrug[mask_piso]))
    ruido_madrug = float(np.std(traco_madrug[mask_piso]))

    tarde_rel = traco_tarde - piso_tarde
    madrug_rel = traco_madrug - piso_madrug

    # Detecção automática do pico final e da entrada no piso plano (entre 50.050 e 50.160 m)
    mask_busca = (eixo_L >= 50_050.0) & (eixo_L <= 50_160.0)
    idxs_busca = np.where(mask_busca)[0]
    idx_pico = int(idxs_busca[int(np.argmax(tarde_rel[idxs_busca]))])
    L_pico_m = float(eixo_L[idx_pico])

    limiar_ruido = max(3.0 * ruido_tarde, 1e-3)
    acima_ruido = idxs_busca[tarde_rel[idxs_busca] > limiar_ruido]
    idx_fim_real = int(acima_ruido[-1]) + 1 if acima_ruido.size > 0 else idx_pico
    L_fim_real_m = float(eixo_L[min(idx_fim_real, n_comum - 1)])

    print("=== ZOOM DO FINAL DA FIBRA ===")
    print(f"Tarde     ({horarios[idx_tarde]}): piso morto = {piso_tarde:.4f} uW | sigma = {ruido_tarde:.5f} uW")
    print(f"Madrugada ({horarios[idx_madrug]}): piso morto = {piso_madrug:.4f} uW | sigma = {ruido_madrug:.5f} uW")
    print(f"Pico final detectado : L = {L_pico_m:.2f} m (índice {idx_pico}) | altura = {tarde_rel[idx_pico]:.4f} uW")
    print(f"Entrada no piso plano: L = {L_fim_real_m:.2f} m (índice {idx_fim_real}) [critério > 3*sigma]")

    # ==========================================================================
    # GRÁFICO: ZOOM DO FINAL DA FIBRA (2 PAINÉIS)
    # ==========================================================================
    m1 = (eixo_L >= l_zoom1_ini) & (eixo_L <= l_zoom1_fim)
    m2 = (eixo_L >= l_zoom2_ini) & (eixo_L <= l_zoom2_fim)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), constrained_layout=True)

    # Painel 1: Últimos ~1,3 km
    ax1.plot(eixo_L[m1], tarde_rel[m1], lw=1.0, label=f"Tarde ({horarios[idx_tarde].strftime('%H:%M')}) - piso")
    ax1.plot(eixo_L[m1], madrug_rel[m1], lw=1.0, alpha=0.85, label=f"Madrugada ({horarios[idx_madrug].strftime('%H:%M')}) - piso")
    ax1.axvline(L_pico_m, color="red", linestyle="--", lw=1.1, label=f"Pico final ({L_pico_m:.1f} m)")
    ax1.axvline(L_fim_real_m, color="black", linestyle=":", lw=1.2, label=f"Fim do sinal ({L_fim_real_m:.1f} m)")
    ax1.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax1.set_title(f"Zoom no final da fibra ({l_zoom1_ini:.0f} a {l_zoom1_fim:.0f} m) — Piso morto subtraído")
    ax1.set_xlabel("Distância L (m)")
    ax1.set_ylabel("Potência acima do piso (µW)")
    ax1.xaxis.set_major_locator(MultipleLocator(100))
    ax1.xaxis.set_minor_locator(MultipleLocator(25))
    ax1.grid(which="major", alpha=0.35)
    ax1.grid(which="minor", alpha=0.15, linestyle=":")
    ax1.legend(loc="upper right", framealpha=0.25)
    

    # Painel 2: Super zoom na terminação (mostrando cada amostra do ADC)
    ax2.axhspan(-3 * ruido_tarde, 3 * ruido_tarde, color="gray", alpha=0.18, label="Faixa de ruído (±3σ)")
    ax2.plot(eixo_L[m2], tarde_rel[m2], "-o", ms=3.0, lw=1.2, label=f"Tarde ({horarios[idx_tarde].strftime('%H:%M')}) - piso")
    ax2.plot(eixo_L[m2], madrug_rel[m2], "-s", ms=2.6, lw=1.1, alpha=0.85, label=f"Madrugada ({horarios[idx_madrug].strftime('%H:%M')}) - piso")
    ax2.axvline(L_pico_m, color="red", linestyle="--", lw=1.2, label=f"Pico final ({L_pico_m:.1f} m)")
    ax2.axvline(L_fim_real_m, color="black", linestyle=":", lw=1.3, label=f"Início do piso plano ({L_fim_real_m:.1f} m)")
    ax2.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax2.set_title(f"Super zoom na terminação ({l_zoom2_ini:.0f} a {l_zoom2_fim:.0f} m) — Resolução nativa ({DL_M:.2f} m/amostra)")
    ax2.set_xlabel("Distância L (m)")
    ax2.set_ylabel("Potência acima do piso (µW)")
    ax2.xaxis.set_major_locator(MultipleLocator(10))
    ax2.xaxis.set_minor_locator(MultipleLocator(2))
    ax2.grid(which="major", alpha=0.35)
    ax2.grid(which="minor", alpha=0.15, linestyle=":")
    ax2.legend(loc="upper right", framealpha=0.25)

    out_img = PASTA_SAIDA / "01_zoom_fim_fibra.png"
    fig.savefig(out_img, dpi=220)
    print(f"\nGráfico salvo em: {out_img}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zoom detalhado no final físico da fibra")
    parser.add_argument("--ini1", type=float, default=49_000.0, help="Início do zoom 1 em metros (padrão: 49000)")
    parser.add_argument("--fim1", type=float, default=50_300.0, help="Fim do zoom 1 em metros (padrão: 50300)")
    parser.add_argument("--ini2", type=float, default=50_000.0, help="Início do super zoom em metros (padrão: 50000)")
    parser.add_argument("--fim2", type=float, default=50_160.0, help="Fim do super zoom em metros (padrão: 50160)")
    args = parser.parse_args()

    main(
        l_zoom1_ini=args.ini1,
        l_zoom1_fim=args.fim1,
        l_zoom2_ini=args.ini2,
        l_zoom2_fim=args.fim2,
    )