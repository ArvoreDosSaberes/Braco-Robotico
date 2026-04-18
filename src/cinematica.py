"""
🦾 Módulo de Cinemática 3D do Braço Robótico — 7 Graus de Liberdade (7-DOF)
============================================================================

Implementa cinemática direta (Forward Kinematics) de um braço robótico
tridimensional com 7 juntas rotacionais, cada uma operando em um eixo
específico (X, Y ou Z) para cobertura completa do espaço 3D.

Disposição dos Motores e Eixos (numeração da ponta para a base)
----------------------------------------------------------------
  J1 — Efetuador (Eixo X)    : Gira a ferramenta sobre o próprio eixo (ponta)
  J2 — Pulso Yaw (Eixo Y)    : Desvio lateral do pulso
  J3 — Pulso Pitch (Eixo Z)  : Flexão do pulso
  J4 — Antebraço (Eixo X)    : Torção/roll do antebraço
  J5 — Cotovelo (Eixo Z)     : Flexão do cotovelo
  J6 — Ombro (Eixo Z)        : Levanta/abaixa o braço (elevação)
  J7 — Base (Eixo Y)         : Gira todo o braço horizontalmente (azimute)

Convenção: J1 é a ponta (efetuador), J7 é a base.
Internamente, a cinemática direta (FK) processa da base→ponta,
mas a numeração visível ao usuário vai da ponta→base.

Com essa configuração:
  - Movimentos em X: J7(Y) + J2(Y) posicionam lateralmente
  - Movimentos em Y: J6(Z) + J5(Z) + J3(Z) controlam altura/alcance
  - Movimentos em Z: J7(Y) fornece profundidade; J4(X) e J1(X) fornecem roll

Modelo do Braço (3D) — ordem física: base → ponta
---------------------------------------------------
  Base ─[J7:Y]─ elo(80) ─[J6:Z]─ elo(70) ─[J5:Z]─ elo(65) ─[J4:X]─
        elo(55) ─[J3:Z]─ elo(45) ─[J2:Y]─ elo(40) ─[J1:X]─ elo(25) ─ Ponta

Algoritmo de Cinemática Direta 3D
-----------------------------------
Utiliza encadeamento de matrizes de rotação 3×3.

Para cada junta i:
  1. Obtém a matriz de rotação R_i para o eixo e ângulo da junta
  2. Acumula a orientação: O_i = O_{i-1} × R_i
  3. Calcula o vetor do elo no mundo: v_i = O_i × [0, L_i, 0]
  4. Nova posição: P_i = P_{i-1} + v_i

Onde:
  - O_i é a orientação acumulada (3×3)
  - [0, L_i, 0] é o elo no frame local (aponta para "cima" = Y+)
  - R_i é a rotação no eixo da junta i

Matrizes de Rotação 3D
-----------------------
  Rx(θ) = [[1,    0,     0  ],    Rotação em torno do eixo X (Roll)
            [0,  cos θ, -sin θ],
            [0,  sin θ,  cos θ]]

  Ry(θ) = [[ cos θ, 0, sin θ],    Rotação em torno do eixo Y (Yaw)
            [  0,    1,   0  ],
            [-sin θ, 0, cos θ]]

  Rz(θ) = [[cos θ, -sin θ, 0],    Rotação em torno do eixo Z (Pitch)
            [sin θ,  cos θ, 0],
            [  0,      0,   1]]
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple
from enum import Enum

from src.logger_config import configurar_logger

log = configurar_logger("cinematica")


# ──────────────────────────────────────────────────────────────────────────────
# Enumeração de Eixos de Rotação
# ──────────────────────────────────────────────────────────────────────────────
class EixoRotacao(Enum):
    """
    Eixo de rotação de uma junta no espaço 3D.
      X — Roll  (rotação em torno do eixo X)
      Y — Yaw   (rotação em torno do eixo Y)
      Z — Pitch (rotação em torno do eixo Z)
    """
    X = "X"
    Y = "Y"
    Z = "Z"


# ──────────────────────────────────────────────────────────────────────────────
# Matrizes de Rotação 3D
# ──────────────────────────────────────────────────────────────────────────────
def matriz_rotacao_x(theta: float) -> np.ndarray:
    """
    Matriz de rotação em torno do eixo X (Roll).

    Rx(θ) = [[1,    0,     0  ],
              [0,  cos θ, -sin θ],
              [0,  sin θ,  cos θ]]

    Parâmetros:
        theta: Ângulo de rotação em radianos.
    Retorna:
        np.ndarray: Matriz 3×3 de rotação.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]], dtype=float)


def matriz_rotacao_y(theta: float) -> np.ndarray:
    """
    Matriz de rotação em torno do eixo Y (Yaw).

    Ry(θ) = [[ cos θ, 0, sin θ],
              [  0,    1,   0  ],
              [-sin θ, 0, cos θ]]

    Parâmetros:
        theta: Ângulo de rotação em radianos.
    Retorna:
        np.ndarray: Matriz 3×3 de rotação.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]], dtype=float)


def matriz_rotacao_z(theta: float) -> np.ndarray:
    """
    Matriz de rotação em torno do eixo Z (Pitch).

    Rz(θ) = [[cos θ, -sin θ, 0],
              [sin θ,  cos θ, 0],
              [  0,      0,   1]]

    Parâmetros:
        theta: Ângulo de rotação em radianos.
    Retorna:
        np.ndarray: Matriz 3×3 de rotação.
    """
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]], dtype=float)


def obter_matriz_rotacao(eixo: EixoRotacao, angulo: float) -> np.ndarray:
    """
    Retorna a matriz de rotação correspondente ao eixo e ângulo dados.

    Parâmetros:
        eixo: EixoRotacao (X, Y ou Z).
        angulo: Ângulo em radianos.
    Retorna:
        np.ndarray: Matriz 3×3 de rotação.
    """
    if eixo == EixoRotacao.X:
        return matriz_rotacao_x(angulo)
    elif eixo == EixoRotacao.Y:
        return matriz_rotacao_y(angulo)
    else:
        return matriz_rotacao_z(angulo)


# Vetor unitário de cada eixo no frame local
VETOR_EIXO = {
    EixoRotacao.X: np.array([1, 0, 0], dtype=float),
    EixoRotacao.Y: np.array([0, 1, 0], dtype=float),
    EixoRotacao.Z: np.array([0, 0, 1], dtype=float),
}

# Direção do elo no frame local: aponta para "cima" (Y+)
DIRECAO_ELO_LOCAL = np.array([0, 1, 0], dtype=float)


# ──────────────────────────────────────────────────────────────────────────────
# Estruturas de Dados
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Junta:
    """
    Representa uma junta rotacional 3D do braço robótico.

    Atributos:
        nome (str): Identificador da junta (ex: "J1-Base(Y)").
        eixo (EixoRotacao): Eixo de rotação (X, Y ou Z).
        angulo (float): Ângulo de rotação atual em radianos.
        angulo_min (float): Limite inferior de rotação (rad).
        angulo_max (float): Limite superior de rotação (rad).
        comprimento_elo (float): Comprimento do elo que sai desta junta (unidades 3D).
        cor (Tuple[int,int,int]): Cor RGB para renderização.
    """
    nome: str
    eixo: EixoRotacao
    angulo: float = 0.0
    angulo_min: float = -math.pi
    angulo_max: float = math.pi
    comprimento_elo: float = 80.0
    cor: Tuple[int, int, int] = (200, 200, 200)


@dataclass
class DadosJunta:
    """
    Dados calculados pela cinemática direta para renderização de cada junta.

    Atributos:
        posicao (np.ndarray): Posição 3D [x, y, z] da junta no mundo.
        eixo_mundo (np.ndarray): Vetor unitário do eixo de rotação em coords mundo.
        direcao_referencia (np.ndarray): Direção que o elo teria se o ângulo fosse 0°.
        direcao_atual (np.ndarray): Direção real do elo após a rotação.
    """
    posicao: np.ndarray
    eixo_mundo: np.ndarray
    direcao_referencia: np.ndarray
    direcao_atual: np.ndarray


@dataclass
class ResultadoCinematica:
    """
    Resultado completo da cinemática direta 3D.

    Atributos:
        posicoes (List[np.ndarray]): Posições 3D de cada ponto (base + 7 juntas).
        dados_juntas (List[DadosJunta]): Dados detalhados de cada junta para rendering.
    """
    posicoes: List[np.ndarray]
    dados_juntas: List[DadosJunta]


# ──────────────────────────────────────────────────────────────────────────────
# Classe Principal do Braço Robótico 3D
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class BracoRobotico:
    """
    Modelo do braço robótico 3D com 7 graus de liberdade.

    O braço é definido por:
      - posicao_base: Coordenada 3D [x, y, z] fixa da base.
      - juntas: Lista de 7 juntas rotacionais com eixos X/Y/Z.

    A cinemática utiliza encadeamento de matrizes de rotação 3×3 para
    calcular as posições no espaço tridimensional.

    Convenção de coordenadas:
      - X: direita (lateral)
      - Y: cima (vertical)
      - Z: frente (profundidade, em direção ao observador)
    """
    posicao_base: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0])
    )
    juntas: List[Junta] = field(default_factory=list)

    def __post_init__(self):
        """Inicializa as 7 juntas com configuração padrão se não fornecidas."""
        if not self.juntas:
            # ── Configuração dos 7 motores/juntas ────────────────────────
            # (nome, eixo, ângulo_inicial, comprimento_elo, cor)
            #
            # Os ângulos iniciais formam uma pose natural com o braço
            # estendido para frente e ligeiramente curvado.
            # Ordem interna: base → ponta (necessário para FK)
            # Numeração do usuário: J7=base ... J1=ponta
            configs = [
                ("J7-Base(Y)",       EixoRotacao.Y,  0.0,            80, (255, 150, 200)),
                ("J6-Ombro(Z)",      EixoRotacao.Z, -math.pi / 3,   70, (150, 100, 255)),
                ("J5-Cotovelo(Z)",   EixoRotacao.Z, -math.pi / 4,   65, (100, 200, 255)),
                ("J4-Antebraço(X)",  EixoRotacao.X,  0.0,           55, (100, 255, 100)),
                ("J3-Pulso(Z)",      EixoRotacao.Z, -math.pi / 6,   45, (255, 255,  50)),
                ("J2-Pulso(Y)",      EixoRotacao.Y,  0.0,           40, (255, 165,   0)),
                ("J1-Efetuador(X)",  EixoRotacao.X,  0.0,           25, (255,  80,  80)),
            ]
            for nome, eixo, angulo, comp, cor in configs:
                self.juntas.append(Junta(
                    nome=nome, eixo=eixo, angulo=angulo,
                    comprimento_elo=comp, cor=cor,
                ))
            log.info(
                f"🦾 Braço robótico 3D inicializado | "
                f"num_juntas={len(self.juntas)} | "
                f"eixos={[j.eixo.value for j in self.juntas]} | "
                f"posicao_base={self.posicao_base.tolist()}"
            )

    def cinematica_direta(self) -> ResultadoCinematica:
        """
        Calcula a posição 3D de cada junta usando cinemática direta.

        Algoritmo (Encadeamento de Matrizes de Rotação):
        -------------------------------------------------
        1. Inicia com orientação = Identidade (3×3) e posição = base.
        2. Para cada junta i:
           a. Calcula a direção de referência (elo se ângulo fosse 0°):
              dir_ref = orientação_atual × [0, 1, 0]
           b. Calcula o eixo de rotação no mundo:
              eixo_mundo = orientação_atual × vetor_eixo_local
           c. Obtém a matriz de rotação R_i para o eixo/ângulo da junta.
           d. Acumula orientação: orientação = orientação × R_i
           e. Calcula o vetor do elo no mundo:
              vetor_elo = orientação × [0, comprimento, 0]
           f. Nova posição: pos = pos_anterior + vetor_elo

        Retorna:
            ResultadoCinematica: Posições 3D e dados detalhados de cada junta.
        """
        orientacao = np.eye(3)  # Matriz identidade 3×3
        posicao = self.posicao_base.copy()
        posicoes = [posicao.copy()]
        dados_juntas = []

        for i, junta in enumerate(self.juntas):
            # a) Direção de referência: para onde o elo iria se θ = 0
            direcao_ref = orientacao @ DIRECAO_ELO_LOCAL

            # b) Eixo de rotação desta junta em coordenadas mundo
            eixo_mundo = orientacao @ VETOR_EIXO[junta.eixo]

            # c) Matriz de rotação para o eixo/ângulo desta junta
            R = obter_matriz_rotacao(junta.eixo, junta.angulo)

            # d) Acumula a rotação na orientação global
            orientacao = orientacao @ R

            # e) Vetor do elo no espaço mundo
            vetor_elo = orientacao @ (DIRECAO_ELO_LOCAL * junta.comprimento_elo)

            # f) Direção real do elo (normalizada)
            direcao_atual = orientacao @ DIRECAO_ELO_LOCAL

            # Armazena dados para renderização
            dados_juntas.append(DadosJunta(
                posicao=posicao.copy(),
                eixo_mundo=eixo_mundo.copy(),
                direcao_referencia=direcao_ref.copy(),
                direcao_atual=direcao_atual.copy(),
            ))

            # Avança a posição
            posicao = posicao + vetor_elo
            posicoes.append(posicao.copy())

        log.debug(
            f"Cinemática 3D calculada | "
            f"efetuador=({posicao[0]:.1f}, {posicao[1]:.1f}, {posicao[2]:.1f}) | "
            f"angulos={[f'{math.degrees(j.angulo):.1f}°' for j in self.juntas]}"
        )
        return ResultadoCinematica(posicoes=posicoes, dados_juntas=dados_juntas)

    def definir_angulo(self, indice: int, angulo: float) -> None:
        """
        Define o ângulo de uma junta específica, respeitando seus limites.

        Parâmetros:
            indice (int): Índice da junta (0 a 6).
            angulo (float): Novo ângulo em radianos.
        """
        if 0 <= indice < len(self.juntas):
            junta = self.juntas[indice]
            angulo_limitado = max(junta.angulo_min, min(junta.angulo_max, angulo))
            angulo_anterior = junta.angulo
            junta.angulo = angulo_limitado
            log.debug(
                f"Ângulo definido | junta={junta.nome} | "
                f"eixo={junta.eixo.value} | "
                f"angulo_anterior={math.degrees(angulo_anterior):.1f}° | "
                f"angulo_novo={math.degrees(angulo_limitado):.1f}°"
            )
        else:
            log.error(
                f"Índice de junta inválido | indice={indice} | "
                f"range_valido=0-{len(self.juntas)-1}"
            )

    def obter_angulos(self) -> List[float]:
        """Retorna os ângulos atuais de todas as juntas em radianos."""
        return [j.angulo for j in self.juntas]

    def obter_angulos_graus(self) -> List[float]:
        """Retorna os ângulos atuais de todas as juntas em graus."""
        return [math.degrees(j.angulo) for j in self.juntas]

    def resetar(self) -> None:
        """Reseta o braço: zera todos os ângulos."""
        for junta in self.juntas:
            junta.angulo = 0.0
        log.info(
            f"↺ Braço resetado | num_juntas={len(self.juntas)} | "
            f"angulos={[0.0] * len(self.juntas)}"
        )

    # ── Paleta de cores para juntas extras ──────────────────────────────
    _CORES_JUNTA = [
        (255, 150, 200), (150, 100, 255), (100, 200, 255),
        (100, 255, 100), (255, 255,  50), (255, 165,   0),
        (255,  80,  80), (200, 120, 255), ( 80, 255, 200),
        (255, 200, 100), (180,  80, 180), (100, 255, 180),
    ]
    _EIXOS_CICLO = [EixoRotacao.Y, EixoRotacao.Z, EixoRotacao.Z,
                    EixoRotacao.X, EixoRotacao.Z, EixoRotacao.Y, EixoRotacao.X]

    def adicionar_junta(self) -> None:
        """
        Adiciona uma nova junta na ponta do braço (antes do efetuador).

        A nova junta recebe um eixo ciclado e comprimento decrescente.
        É inserida como penúltima (a última permanece o efetuador).
        """
        n = len(self.juntas)
        eixo = self._EIXOS_CICLO[n % len(self._EIXOS_CICLO)]
        cor = self._CORES_JUNTA[n % len(self._CORES_JUNTA)]
        comp = max(20, 80 - n * 5)
        num_usr = 1  # Nova junta vira J1 (ponta)
        nome = f"J{num_usr}-Extra({eixo.value})"
        nova = Junta(nome=nome, eixo=eixo, angulo=0.0,
                     comprimento_elo=comp, cor=cor)
        self.juntas.append(nova)
        self._renumerar_juntas()
        log.info(
            f"➕ Junta adicionada | total={len(self.juntas)} | "
            f"eixo={eixo.value} | elo={comp}"
        )

    def remover_junta(self) -> None:
        """
        Remove a última junta (ponta) se houver mais de 2.

        Mantém mínimo de 2 juntas para que o braço funcione.
        """
        if len(self.juntas) <= 2:
            log.warning("⚠️ Mínimo de 2 juntas — não é possível remover")
            return
        removida = self.juntas.pop()
        self._renumerar_juntas()
        log.info(
            f"➖ Junta removida | restantes={len(self.juntas)} | "
            f"removida={removida.nome}"
        )

    def _renumerar_juntas(self) -> None:
        """Renumera os nomes das juntas (J<N>=base ... J1=ponta)."""
        n = len(self.juntas)
        for i, junta in enumerate(self.juntas):
            num = n - i  # base=N, ponta=1
            eixo_str = junta.eixo.value
            if i == 0:
                junta.nome = f"J{num}-Base({eixo_str})"
            elif i == n - 1:
                junta.nome = f"J{num}-Efetuador({eixo_str})"
            else:
                junta.nome = f"J{num}({eixo_str})"

    def cinematica_inversa_ccd(
        self, alvo: np.ndarray, max_iter: int = 200, tolerancia: float = 1.0
    ) -> tuple:
        """
        Calcula ângulos para alcançar uma posição alvo usando CCD.

        Algoritmo CCD (Cyclic Coordinate Descent):
        --------------------------------------------
        Itera repetidamente por todas as juntas (da ponta para a base).
        Para cada junta:
          1. Calcula vetor da junta ao efetuador atual: v_e = ef - pos_junta
          2. Calcula vetor da junta ao alvo: v_t = alvo - pos_junta
          3. Projeta ambos no plano perpendicular ao eixo de rotação:
             v_proj = v - (v · eixo) × eixo
          4. Calcula o ângulo Δθ entre as projeções usando atan2:
             cos = (v_e_proj · v_t_proj) / (|v_e_proj| × |v_t_proj|)
             sin = (v_e_proj × v_t_proj) · eixo / (|v_e_proj| × |v_t_proj|)
             Δθ = atan2(sin, cos)
          5. Aplica: θ_i = θ_i + Δθ × amortecimento

        O método NÃO altera permanentemente os ângulos do braço.
        Salva os ângulos atuais, executa o CCD, e restaura os originais.

        Parâmetros:
            alvo (np.ndarray): Posição 3D [x, y, z] desejada para o efetuador.
            max_iter (int): Número máximo de iterações (padrão: 200).
            tolerancia (float): Erro aceitável em unidades (padrão: 1.0).

        Retorna:
            tuple: (angulos_resultado: List[float], erro_final: float)
        """
        # Salva ângulos originais para restaurar depois
        angulos_salvos = [j.angulo for j in self.juntas]
        amortecimento = 0.8  # Damping para estabilidade
        erro = float("inf")

        log.info(
            f"🧮 IK CCD iniciado | "
            f"alvo=({alvo[0]:.1f}, {alvo[1]:.1f}, {alvo[2]:.1f}) | "
            f"max_iter={max_iter} | tolerancia={tolerancia}"
        )

        for iteracao in range(max_iter):
            resultado = self.cinematica_direta()
            efetuador = resultado.posicoes[-1]
            erro = float(np.linalg.norm(alvo - efetuador))

            if erro < tolerancia:
                log.info(
                    f"🧮 IK CCD convergiu | iter={iteracao} | erro={erro:.2f}"
                )
                break

            # Itera da ponta (idx alto) para a base (idx 0)
            for i in range(len(self.juntas) - 1, -1, -1):
                resultado = self.cinematica_direta()
                efetuador = resultado.posicoes[-1]
                dj = resultado.dados_juntas[i]
                eixo = dj.eixo_mundo

                # Vetores junta→efetuador e junta→alvo
                v_e = efetuador - dj.posicao
                v_t = alvo - dj.posicao

                # Projeta no plano perpendicular ao eixo de rotação
                v_e_proj = v_e - np.dot(v_e, eixo) * eixo
                v_t_proj = v_t - np.dot(v_t, eixo) * eixo

                len_e = float(np.linalg.norm(v_e_proj))
                len_t = float(np.linalg.norm(v_t_proj))

                if len_e < 0.001 or len_t < 0.001:
                    continue  # Eixo alinhado com vetor — sem efeito

                # Ângulo entre projeções (usando atan2 para sinal correto)
                cos_a = np.clip(
                    np.dot(v_e_proj, v_t_proj) / (len_e * len_t), -1.0, 1.0
                )
                sin_a = float(
                    np.dot(np.cross(v_e_proj, v_t_proj), eixo) / (len_e * len_t)
                )
                delta = math.atan2(sin_a, cos_a) * amortecimento

                # Aplica rotação respeitando limites
                self.definir_angulo(i, self.juntas[i].angulo + delta)

        # Captura resultado
        angulos_resultado = [j.angulo for j in self.juntas]

        # Restaura ângulos originais
        for i, a in enumerate(angulos_salvos):
            self.juntas[i].angulo = a

        log.info(
            f"🧮 IK CCD finalizado | erro={erro:.2f} | "
            f"convergiu={'sim' if erro < tolerancia else 'nao'} | "
            f"angulos={[f'{math.degrees(a):.1f}°' for a in angulos_resultado]}"
        )
        return angulos_resultado, erro

    def numero_usuario_para_indice(self, numero_usuario: int) -> int:
        """
        Converte número da junta do usuário (1=ponta, N=base) para índice interno.

        Parâmetros:
            numero_usuario (int): Número da junta (1 a N).
        Retorna:
            int: Índice interno no array de juntas.
        """
        return len(self.juntas) - numero_usuario

    def indice_para_numero_usuario(self, indice: int) -> int:
        """
        Converte índice interno (0=base, N-1=ponta) para número do usuário.

        Parâmetros:
            indice (int): Índice interno.
        Retorna:
            int: Número da junta para o usuário (1=ponta, N=base).
        """
        return len(self.juntas) - indice
