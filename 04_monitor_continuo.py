import argparse
import csv
import glob
import os
import time
from pathlib import Path
import numpy as np
from config_otdr import (
    DL_M,
    PADRAO_ARQUIVO,
    PASTA_DADOS,
    PASTA_SAIDA,
    agrupar_regioes,
    divergencia_estrutural_pct,
    extrair_horario,
    ler_npz_seguro,
    soma_movel,
)

ARQUIVO_BASELINE = PASTA_SAIDA / "baseline_fibra.npz"
ARQUIVO_LOG_CSV = PASTA_SAIDA / "alertas_otdr.csv"
PASTA_SNAPSHOTS = PASTA_SAIDA / "snapshots_nivel3"

# Recorte útil da fibra inteira (evita zona morta inicial e ruído após fim da bobina)
L_INICIO_M = 50.0
L_FIM_M = 50_350.0


class AprendizadoBaseline:
    """Acumula histogramas 0..100% por metro L (~32 MB de RAM para 50 km)."""
    def __init__(self, eixo_L):
        self.eixo_L = eixo_L
        self.N_L = eixo_L.size
        self.hist_perm = np.zeros((self.N_L, 101), dtype=np.uint32)
        self.hist_osc = np.zeros((self.N_L, 101), dtype=np.uint32)
        self.idx_L = np.arange(self.N_L)
        self.n_validos = 0

    def registrar(self, M_perm, M_osc, eom_ok=True):
        if not eom_ok:
            return
        b_perm = np.clip(np.rint(M_perm).astype(np.int32), 0, 100)
        b_osc = np.clip(np.rint(M_osc).astype(np.int32), 0, 100)
        self.hist_perm[self.idx_L, b_perm] += 1
        self.hist_osc[self.idx_L, b_osc] += 1
        self.n_validos += 1

    @staticmethod
    def _percentil(hist, q):
        acum = np.cumsum(hist, axis=1)
        alvo = acum[:, -1:] * (q / 100.0)
        return np.argmax(acum >= alvo, axis=1).astype(np.float32)

    def salvar(self, caminho=ARQUIVO_BASELINE, margem_n1=6.0, margem_n2=8.0, margem_n3=20.0, piso_n3=35.0):
        if self.n_validos == 0:
            raise RuntimeError("Nenhum traço válido registrado para salvar o baseline.")
        p50_perm = self._percentil(self.hist_perm, 50.0)
        p99_perm = self._percentil(self.hist_perm, 99.0)
        p50_osc = self._percentil(self.hist_osc, 50.0)
        p99_osc = self._percentil(self.hist_osc, 99.0)

        lim_n1_L = np.minimum(90.0, p99_perm + margem_n1)
        lim_n2_L = np.minimum(90.0, p99_osc + margem_n2)
        lim_n3_L = np.minimum(95.0, np.maximum(piso_n3, p99_perm + margem_n3))

        np.savez_compressed(
            caminho,
            eixo_L=self.eixo_L,
            n_tracos=self.n_validos,
            p50_perm=p50_perm,
            p99_perm=p99_perm,
            p50_osc=p50_osc,
            p99_osc=p99_osc,
            lim_n1_L=lim_n1_L,
            lim_n2_L=lim_n2_L,
            lim_n3_L=lim_n3_L,
        )
        print(f"\nBaseline salvo em {caminho} ({self.n_validos} traços válidos).")
        print(
            f"Mediana dos limiares -> N1: {np.median(lim_n1_L):.1f}% | "
            f"N2: {np.median(lim_n2_L):.1f}% | N3: {np.median(lim_n3_L):.1f}%"
        )


class MonitorOTDRContinuo:
    def __init__(
        self,
        eixo_L,
        modo="operacao",
        caminho_baseline=ARQUIVO_BASELINE,
        arquivo_csv=ARQUIVO_LOG_CSV,
        pasta_snapshots=PASTA_SNAPSHOTS,
        n_calibracao=20,
        W_espacial=24,
        alpha_suave=0.15,
        alpha_termico=0.0008,
        persistencia_n3=10,
        estab_reancora=40,
        fracao_global_max=0.35,
        lim_deriva_eom_pct=5.0,
        cusum_k=2.0,
        cusum_h=40.0,
        cooldown_log_s=60.0,
    ):
        self.eixo_L = eixo_L
        self.N_L = eixo_L.size
        self.modo = modo
        self.arquivo_csv = Path(arquivo_csv)
        self.pasta_snapshots = Path(pasta_snapshots)
        self.pasta_snapshots.mkdir(parents=True, exist_ok=True)

        self.n_calibracao = n_calibracao
        self.W = W_espacial
        self.alpha_suave = alpha_suave
        self.alpha_termico = alpha_termico
        self.persistencia_n3 = persistencia_n3
        self.estab_reancora = estab_reancora
        self.fracao_global_max = fracao_global_max
        self.lim_deriva_eom = lim_deriva_eom_pct
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.cooldown_log_s = cooldown_log_s

        # Limiares padrão (substituídos por limiares por metro se existir baseline salvo)
        self.lim_n1 = np.full(self.N_L, 12.0, dtype=np.float32)
        self.lim_n2 = np.full(self.N_L, 10.0, dtype=np.float32)
        self.lim_n3 = np.full(self.N_L, 35.0, dtype=np.float32)
        self.p50_perm = np.full(self.N_L, 3.0, dtype=np.float32)
        self.sigma_perm = np.full(self.N_L, 3.0, dtype=np.float32)

        if modo == "operacao" and Path(caminho_baseline).exists():
            with np.load(caminho_baseline) as b:
                if b["eixo_L"].size == self.N_L:
                    self.lim_n1 = b["lim_n1_L"]
                    self.lim_n2 = b["lim_n2_L"]
                    self.lim_n3 = b["lim_n3_L"]
                    self.p50_perm = b["p50_perm"]
                    self.sigma_perm = np.maximum(1.5, (b["p99_perm"] - b["p50_perm"]) / 2.33)
                    print(f"Baseline adaptativo carregado de: {caminho_baseline}")

        self.aprendizado = AprendizadoBaseline(eixo_L) if modo == "aprendizado" else None

        # Estados internos
        self.buffer_cal = []
        self.calibrado = False
        self.ancora_B = None
        self.perfil_suave = None
        self.lam_w = None
        self.media_global_ref = None

        self.cont_n3 = np.zeros(self.N_L, dtype=np.int32)
        self.em_alerta_n3 = np.zeros(self.N_L, dtype=bool)
        self.cont_estab_n3 = np.zeros(self.N_L, dtype=np.int32)
        self.c_rastejo = np.zeros(self.N_L, dtype=np.float32)
        self.ultimo_log_bloco = {}
        self.ultimo_log_eom = None

        if modo == "operacao":
            self._preparar_csv()

    def _preparar_csv(self):
        if not self.arquivo_csv.exists():
            with open(self.arquivo_csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "horario", "nivel", "tipo", "L_inicio_m", "L_fim_m",
                    "L_pico_m", "mudanca_pct", "detalhe"
                ])

    def _gravar_alerta(self, horario, nivel, tipo, L_ini, L_fim, L_pico, pct, detalhe):
        bloco = int(L_pico // 100.0) if L_pico >= 0 else -1
        chave = (nivel, tipo, bloco)
        ultimo = self.ultimo_log_bloco.get(chave)
        if ultimo is not None and (horario - ultimo).total_seconds() < self.cooldown_log_s:
            return
        self.ultimo_log_bloco[chave] = horario

        linha = [
            horario.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            nivel, tipo, f"{L_ini:.1f}", f"{L_fim:.1f}",
            f"{L_pico:.1f}", f"{pct:.1f}", detalhe
        ]
        with open(self.arquivo_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(linha)
        print(f"[{linha[0]}] {tipo} (N{nivel}) | L={L_pico:.1f} m | {pct:.1f}% | {detalhe}")

    def processar_traco(self, traco_uW, horario):
        # FASE 1: calibração rápida da âncora inicial B(L) e ruído local
        if not self.calibrado:
            self.buffer_cal.append(traco_uW)
            if len(self.buffer_cal) >= self.n_calibracao:
                mat = np.vstack(self.buffer_cal)
                self.ancora_B = np.median(mat, axis=0)
                self.perfil_suave = self.ancora_B.copy()
                self.media_global_ref = float(np.median(mat.mean(axis=1)))

                diffs = np.diff(mat, axis=0)
                ruido_L = np.std(diffs, axis=0) / np.sqrt(2.0)
                self.lam_w = soma_movel((2.5 * ruido_L) ** 2, self.W) + 1e-9

                self.buffer_cal.clear()
                self.calibrado = True
                if self.modo == "operacao":
                    self._gravar_alerta(
                        horario, 0, "SISTEMA_ANCORADO",
                        self.eixo_L[0], self.eixo_L[-1], 0.0, 0.0,
                        f"Âncora inicial ({self.N_L} pts; média={self.media_global_ref:.2f} uW)"
                    )
            return

        # FASE 2: métricas de saúde óptica (EOM) e divergência estrutural (%)
        media_global = float(traco_uW.mean())
        deriva_eom_pct = 100.0 * abs(media_global - self.media_global_ref) / (abs(self.media_global_ref) + 1e-9)
        eom_ok = deriva_eom_pct < self.lim_deriva_eom

        self.perfil_suave = (1.0 - self.alpha_suave) * self.perfil_suave + self.alpha_suave * traco_uW
        M_perm = divergencia_estrutural_pct(self.perfil_suave, self.ancora_B, self.W, self.lam_w)
        M_osc = divergencia_estrutural_pct(traco_uW, self.perfil_suave, self.W, self.lam_w)

        # Se estiver em modo aprendizado, registra no histograma e adapta âncora térmica
        if self.modo == "aprendizado":
            self.aprendizado.registrar(M_perm, M_osc, eom_ok=eom_ok)
            calmo = M_osc < 10.0
            self.ancora_B[calmo] = (1.0 - self.alpha_termico) * self.ancora_B[calmo] + self.alpha_termico * self.perfil_suave[calmo]
            return

        # MODO OPERAÇÃO: alertas + CUSUM de rastejo + âncora dinâmica
        if not eom_ok:
            if self.ultimo_log_eom is None or (horario - self.ultimo_log_eom).total_seconds() >= 120.0:
                self.ultimo_log_eom = horario
                self._gravar_alerta(
                    horario, 1, "AVISO_DERIVA_EOM",
                    self.eixo_L[0], self.eixo_L[-1], -1.0, deriva_eom_pct,
                    f"Média global foi de {self.media_global_ref:.2f} para {media_global:.2f} uW"
                )

        frac_afetada = float(np.mean(M_perm >= self.lim_n1))
        eh_global = frac_afetada > self.fracao_global_max

        mask_n2 = M_osc >= self.lim_n2
        mask_n1 = (M_perm >= self.lim_n1) & (~mask_n2) & (~self.em_alerta_n3)

        # Nível 3: reconfiguração física permanente e localizada
        cand_n3 = (M_perm >= self.lim_n3) & (not eh_global)
        self.cont_n3 = np.where(cand_n3, self.cont_n3 + 1, 0)
        novo_n3 = (self.cont_n3 >= self.persistencia_n3) & (~self.em_alerta_n3)

        if np.any(novo_n3):
            self.em_alerta_n3[novo_n3] = True
            for reg in agrupar_regioes(novo_n3, M_perm, self.eixo_L):
                snap_nome = f"nivel3_{horario.strftime('%Y%m%d_%H%M%S')}_{int(reg['L_pico_m'])}m.npz"
                margem = self.W * 2
                s0, s1 = max(0, reg["i0"] - margem), min(self.N_L, reg["i1"] + margem)
                np.savez_compressed(
                    self.pasta_snapshots / snap_nome,
                    eixo_L=self.eixo_L[s0:s1],
                    ancora_antes=self.ancora_B[s0:s1],
                    perfil_depois=self.perfil_suave[s0:s1],
                    horario=horario.isoformat(),
                )
                self._gravar_alerta(
                    horario, 3, "CRITICO_MUDANCA_FISICA",
                    reg["L_ini_m"], reg["L_fim_m"], reg["L_pico_m"], reg["pct_pico"],
                    f"Reconfiguração permanente dos máximos (snapshot: {snap_nome})"
                )

        # Nível 2: oscilações / carros
        for reg in agrupar_regioes(mask_n2 & (~self.em_alerta_n3), M_osc, self.eixo_L):
            self._gravar_alerta(
                horario, 2, "ATENCAO_OSCILACAO",
                reg["L_ini_m"], reg["L_fim_m"], reg["L_pico_m"], reg["pct_pico"],
                "Perturbação transitória/oscilatória"
            )

        # Nível 1: deriva gradual / temperatura
        if eh_global:
            idx_pico = int(np.argmax(M_perm))
            self._gravar_alerta(
                horario, 1, "INFO_DERIVA_TERMICA_GLOBAL",
                self.eixo_L[0], self.eixo_L[-1], float(self.eixo_L[idx_pico]),
                float(M_perm[idx_pico]),
                f"{frac_afetada * 100:.1f}% da fibra com deriva simultânea"
            )
            self.c_rastejo[:] = 0.0
        else:
            for reg in agrupar_regioes(mask_n1, M_perm, self.eixo_L):
                self._gravar_alerta(
                    horario, 1, "INFO_ALTERACAO_GRADUAL",
                    reg["L_ini_m"], reg["L_fim_m"], reg["L_pico_m"], reg["pct_pico"],
                    "Alteração gradual leve nos máximos"
                )

            # Ramo CUSUM paralelo para rastejo muito lento e localizado
            z_rastejo = (M_perm - self.p50_perm) / self.sigma_perm
            self.c_rastejo = np.maximum(0.0, self.c_rastejo + (z_rastejo - self.cusum_k))
            mask_rastejo = (self.c_rastejo >= self.cusum_h) & (~self.em_alerta_n3)
            if np.any(mask_rastejo):
                for reg in agrupar_regioes(mask_rastejo, M_perm, self.eixo_L):
                    self._gravar_alerta(
                        horario, 2, "ATENCAO_RASTEJO_CUSUM",
                        reg["L_ini_m"], reg["L_fim_m"], reg["L_pico_m"], reg["pct_pico"],
                        "Desvio persistente lento detectado pelo acumulador CUSUM"
                    )
                self.c_rastejo[mask_rastejo] = 0.0

        # Âncora dinâmica: adaptação térmica lenta onde está calmo
        calmo_adaptar = (~mask_n2) & (~self.em_alerta_n3) & (M_perm < self.lim_n3)
        self.ancora_B[calmo_adaptar] = (
            (1.0 - self.alpha_termico) * self.ancora_B[calmo_adaptar]
            + self.alpha_termico * self.perfil_suave[calmo_adaptar]
        )

        # Reancoragem pós-Nível 3 após estabilização
        estavel_novo = self.em_alerta_n3 & (M_osc < self.lim_n2 * 0.6)
        self.cont_estab_n3 = np.where(estavel_novo, self.cont_estab_n3 + 1, 0)
        reancorar = self.cont_estab_n3 >= self.estab_reancora

        if np.any(reancorar):
            for reg in agrupar_regioes(reancorar, M_perm, self.eixo_L):
                self._gravar_alerta(
                    horario, 0, "REANCORAGEM_POS_EVENTO",
                    reg["L_ini_m"], reg["L_fim_m"], reg["L_pico_m"], reg["pct_pico"],
                    "Novo estado estabilizado; âncora atualizada"
                )
            self.ancora_B[reancorar] = self.perfil_suave[reancorar]
            self.em_alerta_n3[reancorar] = False
            self.cont_n3[reancorar] = 0
            self.cont_estab_n3[reancorar] = 0
            self.c_rastejo[reancorar] = 0.0


def executar(modo="aprendizado", tempo_real=False, max_arquivos=None, intervalo_s=1.0):
    padrao = os.path.join(str(PASTA_DADOS), PADRAO_ARQUIVO)
    arquivos = sorted(glob.glob(padrao))
    while not arquivos:
        if not tempo_real:
            raise FileNotFoundError(f"Nenhum arquivo encontrado em: {padrao}")
        print("Aguardando primeiro arquivo do sensor...")
        time.sleep(intervalo_s)
        arquivos = sorted(glob.glob(padrao))

    with np.load(arquivos[0], mmap_mode="r") as npz:
        n_total = npz["dados"].shape[-1]

    idx_ini = max(0, int(L_INICIO_M / DL_M))
    idx_fim = min(n_total, int(L_FIM_M / DL_M))
    eixo_L = np.arange(idx_ini, idx_fim, dtype=np.float64) * DL_M

    monitor = MonitorOTDRContinuo(eixo_L=eixo_L, modo=modo)
    processados = set()
    t0 = time.time()
    print(f"Iniciando em modo '{modo}' | Fibra: {eixo_L[0]:.1f} m a {eixo_L[-1]:.1f} m ({eixo_L.size} pts)")

    try:
        while True:
            novos = [f for f in sorted(glob.glob(padrao)) if f not in processados]
            if max_arquivos is not None:
                restante = max_arquivos - len(processados)
                novos = novos[:max(0, restante)]

            for caminho in novos:
                traco = ler_npz_seguro(caminho, idx_ini, idx_fim, converter_uW=True)
                horario = extrair_horario(caminho)
                monitor.processar_traco(traco, horario)
                processados.add(caminho)

                if len(processados) % 1000 == 0:
                    print(f"Processados: {len(processados)} arquivos ({time.time() - t0:.1f} s)")

            if not tempo_real or (max_arquivos is not None and len(processados) >= max_arquivos):
                break
            time.sleep(intervalo_s)
    except KeyboardInterrupt:
        print("\nExecução interrompida pelo usuário.")
    finally:
        if modo == "aprendizado" and monitor.aprendizado is not None:
            monitor.aprendizado.salvar(ARQUIVO_BASELINE)
        print(f"Concluído. Total processado: {len(processados)} arquivos.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor contínuo OTDR (fibra inteira)")
    parser.add_argument("--modo", choices=["aprendizado", "operacao"], default="aprendizado")
    parser.add_argument("--tempo-real", action="store_true", help="Fica vigiando a pasta continuamente")
    parser.add_argument("--max-arquivos", type=int, default=None, help="Limita nº de arquivos para testes rápidos")
    args = parser.parse_args()

    executar(modo=args.modo, tempo_real=args.tempo_real, max_arquivos=args.max_arquivos)