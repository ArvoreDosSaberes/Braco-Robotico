"""
📋 Módulo de Configuração de Logging
====================================
Configura o sistema de logging para toda a aplicação.
Todos os logs são armazenados na pasta 'logs/' com formato padronizado:
  - Data/Hora
  - Nome do arquivo
  - Nome da função
  - Linha
  - Mensagem descritiva
  - Parâmetros relevantes (não sensíveis)

Cada linha é identificada com emoticons conforme o contexto:
  🟢 INFO    - Informações gerais
  🔵 DEBUG   - Detalhes de depuração
  🟡 WARNING - Avisos
  🔴 ERROR   - Erros
  🚨 CRITICAL - Erros críticos
"""

import logging
import os
from datetime import datetime


# ──────────────────────────────────────────────────────────────────────────────
# Diretório de logs
# ──────────────────────────────────────────────────────────────────────────────
PROJETO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJETO_ROOT, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Mapeamento de emoticons por nível de log
# ──────────────────────────────────────────────────────────────────────────────
EMOTICONS = {
    logging.DEBUG: "🔵",
    logging.INFO: "🟢",
    logging.WARNING: "🟡",
    logging.ERROR: "🔴",
    logging.CRITICAL: "🚨",
}


class EmoticonFormatter(logging.Formatter):
    """
    Formatter personalizado que adiciona emoticons ao início de cada linha de log.
    Formato: [EMOTICON] DATA | ARQUIVO | FUNCAO | LINHA | MENSAGEM
    """

    def format(self, record):
        emoticon = EMOTICONS.get(record.levelno, "⚪")
        record.emoticon = emoticon
        record.arquivo = record.filename
        record.funcao = record.funcName
        record.linha = record.lineno
        return super().format(record)


def configurar_logger(nome: str) -> logging.Logger:
    """
    Cria e configura um logger com saída para arquivo e console.

    Parâmetros:
        nome (str): Nome do módulo que está solicitando o logger.

    Retorna:
        logging.Logger: Logger configurado e pronto para uso.
    """
    logger = logging.getLogger(nome)

    # Evita adicionar handlers duplicados
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ── Formato padronizado ──────────────────────────────────────────────
    formato = (
        "%(emoticon)s %(asctime)s | %(arquivo)s | %(funcao)s | "
        "linha:%(linha)d | %(message)s"
    )
    formatter = EmoticonFormatter(formato, datefmt="%Y-%m-%d %H:%M:%S")

    # ── Handler para arquivo ─────────────────────────────────────────────
    data_atual = datetime.now().strftime("%Y-%m-%d")
    arquivo_log = os.path.join(LOGS_DIR, f"braco_robotico_{data_atual}.log")
    file_handler = logging.FileHandler(arquivo_log, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # ── Handler para console ─────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(
        f"Logger inicializado | modulo={nome} | arquivo_log={arquivo_log}"
    )

    return logger
