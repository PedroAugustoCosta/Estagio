from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from config_otdr import (
    DL_M,
    PASTA_SAIDA,
    extrair_horario,
    ler_npz_seguro,
    listar_arquivos,
)

def main():
    arquivos = listar_arquivos()
    print(f"Total de arquivos encontrados: {len(arquivos)}")
    print(f"Primeiro arquivo: {arquivos[0]}")
    print(f"Último arquivo  : {arquivos[-1]}")

    # 1. Inspeção estrutural do primeiro arquivo
    with np.load(arquivos[0], mmap_mode="r") as npz:
        print("\n=== ESTRUTURA DO .NPZ ===")
        print("Chaves:", npz.files)
        arr = npz["dados"]
        print(f"Shape : {arr.shape} | Dtype: {arr.dtype}")
        print(f"ADC   : min={arr.min():.2f}, max={arr.max():.2f}, media={arr.mean():.2f}")
        n_pontos = arr.shape[-1]
        print(f"Passo espacial dL = {DL_M:.4f} m | Extensão total ≈ {n_pontos * DL_M / 1000:.2f} km")

    # 2. Encontra o arquivo mais próximo das 14:00 (piso baixo) e das 04:00 (piso alto)
    horarios = [extrair_horario(f) for f in arquivos]
    dia_ini = horarios[0].date()
    alvo_tarde = datetime(dia_ini.year, dia_ini.month, dia_ini.day, 14, 0, 0)
    alvo_madrug = datetime.fromtimestamp(alvo_tarde.timestamp() + 14 * 3600)  # 04:00 do dia seguinte

    idx_tarde = int(np.argmin([abs((h - alvo_tarde).total_seconds()) for h in horarios]))
    idx_madrug = int(np.argmin([abs((h - alvo_madrug).total_seconds()) for h in horarios]))

    traco_tarde = ler_npz_seguro(arquivos[idx_tarde], converter_uW=True)
    traco_madrug = ler_npz_seguro(arquivos[idx_madrug], converter_uW=True)

    # Garante o mesmo comprimento caso algum arquivo venha com 1 amostra a menos (79999 vs 80000)
    n_comum = min(traco_tarde.size, traco_madrug.size)
    traco_tarde = traco_tarde[:n_comum]
    traco_madrug = traco_madrug[:n_comum]
    eixo_L = np.arange(n_comum) * DL_M

    # Comparação no trecho final (50.000 m a 50.500 m) e na zona plana após 50.350 m
    mask_50 = (eixo_L >= 50_000) & (eixo_L <= 50_500)
    mask_morta = (eixo_L >= 50_380) & (eixo_L <= 50_500)

    print("\n=== DIAGNÓSTICO DE DERIVA (TARDE vs. MADRUGADA) ===")
    print(f"Tarde     ({horarios[idx_tarde]}): média fibra={traco_tarde.mean():.3f} uW | piso morto={traco_tarde[mask_morta].mean():.3f} uW")
    print(f"Madrugada ({horarios[idx_madrug]}): média fibra={traco_madrug.mean():.3f} uW | piso morto={traco_madrug[mask_morta].mean():.3f} uW")
    delta_global = traco_madrug.mean() - traco_tarde.mean()
    delta_morto = traco_madrug[mask_morta].mean() - traco_tarde[mask_morta].mean()
    print(f"Diferença média global: {delta_global:+.3f} uW | Diferença no piso morto: {delta_morto:+.3f} uW")

    # 3. Gráfico comparativo
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    ax1.plot(eixo_L / 1000.0, traco_tarde, lw=0.8, label=f"Tarde ({horarios[idx_tarde].strftime('%H:%M')})")
    ax1.plot(eixo_L / 1000.0, traco_madrug, lw=0.8, alpha=0.8, label=f"Madrugada ({horarios[idx_madrug].strftime('%H:%M')})")
    ax1.set_title("Fibra completa: comparação de nível de fundo (deriva EOM)")
    ax1.set_xlabel("Distância (km)")
    ax1.set_ylabel("Potência (µW)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(eixo_L[mask_50], traco_tarde[mask_50], lw=1.0, label="Tarde")
    ax2.plot(eixo_L[mask_50], traco_madrug[mask_50], lw=1.0, alpha=0.85, label="Madrugada")
    ax2.axvline(50_350, color="gray", linestyle="--", label="Fim útil (~50.350 m)")
    ax2.set_title("Zoom 50,0 a 50,5 km (se a zona plana subiu igual, há leak laser / offset)")
    ax2.set_xlabel("Distância L (m)")
    ax2.set_ylabel("Potência (µW)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_img = PASTA_SAIDA / "01_diagnostico_eom.png"
    plt.savefig(out_img, dpi=200)
    print(f"\nGráfico salvo em: {out_img}")
    plt.show()


if __name__ == "__main__":
    main()