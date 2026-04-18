"""
💾 Módulo de Gravação de Movimentos em CSV
==========================================

Grava os movimentos do braço robótico em arquivos CSV para posterior
análise ou reprodução. Cada gravação contém:

  - Timestamp relativo (segundos desde o início da gravação)
  - Ângulos de todas as 7 juntas (em graus)
  - Posição 3D (x, y, z) do efetuador final

Formato do CSV:
  timestamp,j1_graus,j2_graus,j3_graus,j4_graus,j5_graus,j6_graus,j7_graus,efetuador_x,efetuador_y,efetuador_z

Os arquivos são salvos na pasta 'gravacoes/' com nome baseado na data/hora.
"""

import csv
import os
import time
from datetime import datetime
from typing import List, Optional, Tuple, Union

from src.logger_config import configurar_logger

log = configurar_logger("gravador_csv")

# ──────────────────────────────────────────────────────────────────────────────
# Diretório de gravações
# ──────────────────────────────────────────────────────────────────────────────
PROJETO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAVACOES_DIR = os.path.join(PROJETO_ROOT, "gravacoes")
os.makedirs(GRAVACOES_DIR, exist_ok=True)


class GravadorCSV:
    """
    Gerencia a gravação de movimentos do braço robótico em CSV.

    Fluxo de uso:
        1. gravador.iniciar_gravacao()    → Cria novo arquivo CSV
        2. gravador.gravar_frame(...)     → Adiciona um frame de dados
        3. gravador.parar_gravacao()      → Finaliza e fecha o arquivo

    Atributos:
        gravando (bool): Indica se está gravando atualmente.
        arquivo_atual (str): Caminho do arquivo CSV em uso.
        frames_gravados (int): Quantidade de frames gravados na sessão atual.
    """

    def __init__(self):
        self.gravando: bool = False
        self.arquivo_atual: Optional[str] = None
        self._writer: Optional[csv.writer] = None
        self._file_handle = None
        self._tempo_inicio: float = 0.0
        self.frames_gravados: int = 0

        log.info(f"GravadorCSV inicializado | diretorio_gravacoes={GRAVACOES_DIR}")

    def iniciar_gravacao(self) -> str:
        """
        Inicia uma nova sessão de gravação criando um arquivo CSV.

        Retorna:
            str: Caminho completo do arquivo CSV criado.
        """
        if self.gravando:
            log.warning("Tentativa de iniciar gravação já em andamento | ignorando")
            return self.arquivo_atual

        # Gera nome do arquivo com timestamp
        agora = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        nome_arquivo = f"movimento_{agora}.csv"
        self.arquivo_atual = os.path.join(GRAVACOES_DIR, nome_arquivo)

        # Abre arquivo e escreve cabeçalho
        self._file_handle = open(self.arquivo_atual, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file_handle)

        # ── Cabeçalho do CSV ────────────────────────────────────────────
        cabecalho = [
            "timestamp_s",
            "j1_graus", "j2_graus", "j3_graus", "j4_graus",
            "j5_graus", "j6_graus", "j7_graus",
            "efetuador_x", "efetuador_y", "efetuador_z",
        ]
        self._writer.writerow(cabecalho)

        self._tempo_inicio = time.time()
        self.frames_gravados = 0
        self.gravando = True

        log.info(
            f"📹 Gravação INICIADA | arquivo={self.arquivo_atual} | "
            f"cabecalho={cabecalho}"
        )
        return self.arquivo_atual

    def gravar_frame(
        self,
        angulos_graus: List[float],
        pos_efetuador: Union[Tuple[float, float], Tuple[float, float, float]],
    ) -> None:
        """
        Grava um frame (instante) dos dados do braço.

        Parâmetros:
            angulos_graus (List[float]): Ângulos das 7 juntas em graus.
            pos_efetuador: Posição (x, y, z) do efetuador (3D).
        """
        if not self.gravando:
            return

        timestamp = time.time() - self._tempo_inicio

        # Suporta tanto 2D (x,y) quanto 3D (x,y,z)
        z = pos_efetuador[2] if len(pos_efetuador) > 2 else 0.0
        linha = [
            f"{timestamp:.3f}",
            *[f"{a:.2f}" for a in angulos_graus],
            f"{pos_efetuador[0]:.1f}",
            f"{pos_efetuador[1]:.1f}",
            f"{z:.1f}",
        ]
        self._writer.writerow(linha)
        self.frames_gravados += 1

        # Log a cada 30 frames para não sobrecarregar
        if self.frames_gravados % 30 == 0:
            log.debug(
                f"Frame gravado | frame={self.frames_gravados} | "
                f"timestamp={timestamp:.3f}s | "
                f"angulos={[f'{a:.1f}°' for a in angulos_graus]}"
            )

    def parar_gravacao(self) -> Optional[str]:
        """
        Finaliza a gravação atual e fecha o arquivo CSV.

        Retorna:
            Optional[str]: Caminho do arquivo gravado, ou None se não estava gravando.
        """
        if not self.gravando:
            log.warning("Tentativa de parar gravação inexistente | ignorando")
            return None

        duracao = time.time() - self._tempo_inicio
        arquivo = self.arquivo_atual

        self._file_handle.close()
        self._file_handle = None
        self._writer = None
        self.gravando = False

        log.info(
            f"⏹️ Gravação PARADA | arquivo={arquivo} | "
            f"frames={self.frames_gravados} | "
            f"duracao={duracao:.1f}s"
        )

        frames = self.frames_gravados
        self.frames_gravados = 0
        self.arquivo_atual = None

        return arquivo

    def listar_gravacoes(self) -> List[str]:
        """
        Lista todos os arquivos de gravação existentes.

        Retorna:
            List[str]: Lista de caminhos de arquivos CSV na pasta de gravações.
        """
        arquivos = sorted(
            [
                os.path.join(GRAVACOES_DIR, f)
                for f in os.listdir(GRAVACOES_DIR)
                if f.endswith(".csv")
            ]
        )
        log.info(f"Gravações listadas | quantidade={len(arquivos)}")
        return arquivos
