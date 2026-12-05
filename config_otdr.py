import glob
import os
import time
from datetime import datetime
from pathlib import Path
import numpy as np

# ==============================================================================
# CAMINHOS E PARÂMETROS FÍSICOS (DO PRINT E DO NOTEBOOK DO PROFESSOR)
# ==============================================================================
PASTA_DADOS = Path(
    r"D:\ESTAGIO\DADOS\medidas\dados_dpd80_par_medio_100ns2.0_de_media3.0_de_intervalo_20261123_120515_993049"
)
PADRAO_ARQUIVO = "cap*.npz*"

PASTA_SAIDA = Path("resultados_otdr")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
ARQUIVO_CACHE_50KM = PASTA_SAIDA / "cache_50_50_5km.npz"

# Calibração ADC -> Potência óptica (uW): potencia_uW = A_CAL * adc + B_CAL
A_CAL = 9.85999964e-03
B_CAL = -8.12042847e+01

# Parâmetros de distância (80 MHz, fibra padrão n=1.468)
C_LUZ = 299_792_458.0
N_FIBRA = 1.468
FS_HZ = 80e6
DL_M = C_LUZ / (2.0 * N_FIBRA * FS_HZ)  # ~1,276 m por amostra


# ==============================================================================
# LEITURA E CACHE DE ARQUIVOS .NPZ
# ==============================================================================
def listar_arquivos(pasta=PASTA_DADOS):
    padrao = os.path.join(str(pasta), PADRAO_ARQUIVO)
    arquivos = sorted(glob.glob(padrao))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo encontrado em: {padrao}")
    return arquivos


def extrair_horario(caminho):
    try:
        parte = os.path.basename(caminho).rsplit("_inicio_", 1)[1].split("_fim_", 1)[0]
        return datetime.strptime(parte, "%Y%m%d_%H%M%S_%f")
    except Exception:
        return datetime.now()


def ler_npz_seguro(caminho, idx_ini=None, idx_fim=None, converter_uW=True, tentativas=5, espera_s=0.2):
    """Lê o array 'dados' (1D ou 2D) com retry caso o sensor ainda esteja gravando."""
    for tentativa in range(tentativas):
        try:
            with np.load(caminho, mmap_mode="r") as npz:
                arr = npz["dados"]
                if arr.ndim == 2:
                    fatia = arr[:, idx_ini:idx_fim].mean(axis=0)
                else:
                    fatia = arr[idx_ini:idx_fim]
                traco = np.asarray(fatia, dtype=np.float64)
            return (A_CAL * traco + B_CAL) if converter_uW else traco
        except Exception:
            if tentativa == tentativas - 1:
                raise
            time.sleep(espera_s)


def carregar_recorte_com_cache(
    L_min_m=50_000.0,
    L_max_m=50_500.0,
    max_arquivos=None,
    usar_cache=True,
):
    """
    Carrega o trecho L_min_m..L_max_m em potência (uW) e salva em cache local
    para não precisar reler os 25.462 arquivos nos testes seguintes.
    """
    if usar_cache and max_arquivos is None and ARQUIVO_CACHE_50KM.exists():
        print(f"Carregando recorte do cache: {ARQUIVO_CACHE_50KM}")
        with np.load(ARQUIVO_CACHE_50KM) as c:
            return c["P"], c["eixo_L"], c["horarios"]

    arquivos = listar_arquivos()
    if max_arquivos is not None:
        arquivos = arquivos[:max_arquivos]

    with np.load(arquivos[0], mmap_mode="r") as npz:
        n_total = npz["dados"].shape[-1]

    idx_ini = max(0, int(L_min_m / DL_M))
    idx_fim = min(n_total, int(L_max_m / DL_M))
    if idx_ini >= idx_fim:
        raise ValueError(
            f"Recorte [{L_min_m}, {L_max_m}] m fora do tamanho da fibra ({n_total * DL_M:.1f} m)."
        )

    n_arq = len(arquivos)
    n_pts = idx_fim - idx_ini
    P = np.empty((n_arq, n_pts), dtype=np.float32)
    horarios = np.empty(n_arq, dtype="datetime64[us]")

    t0 = time.time()
    for i, caminho in enumerate(arquivos):
        P[i] = ler_npz_seguro(caminho, idx_ini, idx_fim, converter_uW=True)
        horarios[i] = extrair_horario(caminho)
        if (i + 1) % 2000 == 0 or (i + 1) == n_arq:
            print(f"Lidos {i + 1}/{n_arq} arquivos ({time.time() - t0:.1f} s)")

    eixo_L = np.arange(idx_ini, idx_fim, dtype=np.float64) * DL_M

    if usar_cache and max_arquivos is None:
        np.savez_compressed(ARQUIVO_CACHE_50KM, P=P, eixo_L=eixo_L, horarios=horarios)
        print(f"Cache salvo em: {ARQUIVO_CACHE_50KM}")

    return P, eixo_L, horarios


# ==============================================================================
# MÉTRICAS VETORIZADAS (DIVERGÊNCIA ESTRUTURAL % E AGRUPAMENTO DE TRECHOS)
# ==============================================================================
def soma_movel(arr, W):
    cs = np.cumsum(arr, axis=-1, dtype=np.float64)
    zeros = np.zeros(arr.shape[:-1] + (1,), dtype=np.float64)
    cs = np.concatenate([zeros, cs], axis=-1)
    return cs[..., W:] - cs[..., :-W]


def divergencia_estrutural_pct(X, Y, W=24, lam=1e-4):
    """
    Calcula divergência estrutural (%) dos máximos/mínimos em janelas de largura W.
    Aceita X 1D (N_L,) ou 2D (T, N_L) e Y 1D (N_L,) ou 2D (T, N_L).
    """
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    era_1d = X64.ndim == 1
    if era_1d:
        X64 = X64[None, :]
    if Y64.ndim == 1:
        Y64 = np.broadcast_to(Y64[None, :], X64.shape)

    lam_arr = np.asarray(lam, dtype=np.float64)
    if lam_arr.ndim == 1:
        lam_arr = lam_arr[None, :]

    sx = soma_movel(X64, W)
    sy = soma_movel(Y64, W)
    sxx = soma_movel(X64 * X64, W)
    syy = soma_movel(Y64 * Y64, W)
    sxy = soma_movel(X64 * Y64, W)

    cov = sxy - (sx * sy) / W
    vx = np.maximum(0.0, sxx - (sx * sx) / W)
    vy = np.maximum(0.0, syy - (sy * sy) / W)

    r_reg = (cov + lam_arr) / np.sqrt((vx + lam_arr) * (vy + lam_arr))
    div_pct = 100.0 * (1.0 - np.clip(r_reg, 0.0, 1.0))

    pad_esq = W // 2
    pad_dir = X64.shape[1] - div_pct.shape[1] - pad_esq
    out = np.pad(div_pct, ((0, 0), (pad_esq, pad_dir)), mode="edge")
    return out[0] if era_1d else out


def agrupar_regioes(mascara, valores, eixo_L):
    """Agrupa amostras contíguas em alerta em um único evento por trecho físico."""
    if not np.any(mascara):
        return []
    m = np.concatenate(([False], mascara, [False]))
    inicios = np.where(m[1:] & ~m[:-1])[0]
    fins = np.where(~m[1:] & m[:-1])[0]
    regioes = []
    for i0, i1 in zip(inicios, fins):
        idx_pico = i0 + int(np.argmax(valores[i0:i1]))
        regioes.append({
            "i0": int(i0),
            "i1": int(i1),
            "L_ini_m": float(eixo_L[i0]),
            "L_fim_m": float(eixo_L[i1 - 1]),
            "L_pico_m": float(eixo_L[idx_pico]),
            "pct_pico": float(valores[idx_pico]),
        })
    return regioes