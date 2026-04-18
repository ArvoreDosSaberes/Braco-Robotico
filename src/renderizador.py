"""
🎨 Módulo de Renderização 3D — Visualização do Braço Robótico
=============================================================

Renderiza o braço robótico 3D em uma tela 2D usando projeção ortográfica
com câmera orbital. O usuário pode rotacionar a câmera com o botão
direito do mouse para ver o braço de diferentes ângulos.

Sistema de Câmera
-----------------
A câmera orbita ao redor da base do braço, definida por:
  - azimute (float): Ângulo horizontal em torno do eixo Y (radianos)
  - elevacao (float): Ângulo vertical (radianos)
  - zoom (float): Fator de escala da projeção

Projeção 3D → 2D (Ortográfica)
-------------------------------
Para projetar um ponto 3D (x, y, z) na tela 2D:
  1. Translada: p = ponto_3d - alvo_camera
  2. Rota em Y por -azimute:
     x' = x·cos(-az) + z·sin(-az)
     z' = -x·sin(-az) + z·cos(-az)
  3. Rota em X por -elevação:
     y' = y·cos(-el) - z'·sin(-el)
     z'' = y·sin(-el) + z'·cos(-el)
  4. Projeta: tela_x = centro_x + x'·zoom
              tela_y = centro_y - y'·zoom  (Y invertido: tela cresce p/ baixo)
  5. z'' é a profundidade (para ordenação e efeitos visuais)

Convenções Visuais
------------------
  - Grade no chão (Y=0): referência espacial
  - Eixos XYZ coloridos: X=vermelho, Y=verde, Z=azul
  - Elos coloridos: cada junta tem cor distinta
  - Linhas pontilhadas: eixo de referência (0°) de cada junta
  - Arcos: ângulo de rotação atual
  - Rótulos: nome da junta, eixo de rotação, ângulo em graus
  - Junta selecionada: anel amarelo destacado
"""

import math
import time
import numpy as np
from typing import List, Optional, Tuple

import pygame

from src.cinematica import BracoRobotico, ResultadoCinematica, DIRECAO_ELO_LOCAL, EixoRotacao
from src.logger_config import configurar_logger

log = configurar_logger("renderizador")


# ──────────────────────────────────────────────────────────────────────────────
# Constantes de Cores
# ──────────────────────────────────────────────────────────────────────────────
PRETO = (0, 0, 0)
BRANCO = (255, 255, 255)
CINZA_ESCURO = (40, 40, 45)
CINZA_MEDIO = (80, 80, 90)
CINZA_CLARO = (150, 150, 160)
AMARELO = (255, 255, 0)
VERDE = (0, 200, 100)
VERMELHO = (220, 60, 60)
VERMELHO_EIXO = (200, 50, 50)
VERDE_EIXO = (50, 200, 50)
AZUL_EIXO = (50, 80, 200)
AZUL = (60, 130, 220)
LARANJA = (255, 165, 0)

# ──────────────────────────────────────────────────────────────────────────────
# Constantes de Layout
# ──────────────────────────────────────────────────────────────────────────────
LARGURA_TELA = 1280
ALTURA_TELA = 800
RAIO_JUNTA = 8
RAIO_SELECAO = 14
LARGURA_ELO = 5
TAMANHO_FONTE = 15
TAMANHO_FONTE_TITULO = 20
PAINEL_LARGURA = 300
PAINEL_X = LARGURA_TELA - PAINEL_LARGURA
# Centro da área de desenho (excluindo o painel)
BARRA_ZOOM_ALTURA = 30
CENTRO_DESENHO_X = PAINEL_X // 2
CENTRO_DESENHO_Y = (ALTURA_TELA - BARRA_ZOOM_ALTURA) // 2


# ──────────────────────────────────────────────────────────────────────────────
# Câmera Orbital 3D
# ──────────────────────────────────────────────────────────────────────────────
class Camera:
    """
    Câmera orbital que gira ao redor de um ponto alvo.

    A câmera é definida por coordenadas esféricas:
      - azimute: ângulo horizontal (rotação em torno de Y)
      - elevacao: ângulo vertical
      - zoom: fator de escala

    A projeção é ortográfica (sem perspectiva), o que facilita
    a leitura dos ângulos e posições no espaço 3D.

    Atributos:
        azimute (float): Ângulo horizontal em radianos (padrão: 30°).
        elevacao (float): Ângulo vertical em radianos (padrão: 25°).
        zoom (float): Fator de escala (padrão: 2.0).
        alvo (np.ndarray): Ponto 3D que a câmera olha.
    """

    def __init__(self):
        self.azimute: float = math.radians(30)
        self.elevacao: float = math.radians(25)
        self.zoom: float = 2.0
        self.alvo: np.ndarray = np.array([0, 100, 0], dtype=float)

    def resetar(self) -> None:
        """Restaura a câmera para os valores iniciais padrão."""
        self.azimute = math.radians(30)
        self.elevacao = math.radians(25)
        self.zoom = 2.0
        self.alvo = np.array([0, 100, 0], dtype=float)

    def projetar(self, ponto_3d: np.ndarray) -> Tuple[Tuple[int, int], float]:
        """
        Projeta um ponto 3D para coordenadas 2D na tela.

        Algoritmo:
        ----------
        1. Translada o ponto para o referencial da câmera (centrado no alvo).
        2. Aplica rotação pelo azimute (em torno de Y).
        3. Aplica rotação pela elevação (em torno de X).
        4. Projeta ortograficamente: descarta profundidade (z'').
        5. Escala pelo zoom e centraliza na tela.

        Parâmetros:
            ponto_3d (np.ndarray): Coordenada [x, y, z] no mundo.

        Retorna:
            Tuple[Tuple[int,int], float]: ((tela_x, tela_y), profundidade)
        """
        # 1. Translada para referencial da câmera
        p = ponto_3d - self.alvo

        # 2. Rotação pelo azimute (em torno de Y)
        ca = math.cos(-self.azimute)
        sa = math.sin(-self.azimute)
        x1 = p[0] * ca + p[2] * sa
        y1 = p[1]
        z1 = -p[0] * sa + p[2] * ca

        # 3. Rotação pela elevação (em torno de X)
        ce = math.cos(-self.elevacao)
        se = math.sin(-self.elevacao)
        x2 = x1
        y2 = y1 * ce - z1 * se
        z2 = y1 * se + z1 * ce

        # 4. Projeção ortográfica + escala + centralização
        tela_x = int(CENTRO_DESENHO_X + x2 * self.zoom)
        tela_y = int(CENTRO_DESENHO_Y - y2 * self.zoom)  # Y invertido

        return (tela_x, tela_y), z2

    def pan(self, dx_tela: float, dy_tela: float) -> None:
        """
        Desloca o alvo da câmera no plano da tela (pan).

        Converte o delta em pixels para um deslocamento 3D no mundo,
        usando os vetores "direita" e "cima" da câmera.

        Algoritmo:
        ----------
        1. Calcula o vetor "direita" da câmera (perpendicular à direção
           de visão, no plano horizontal rotacionado pelo azimute).
        2. Calcula o vetor "cima" da câmera (perpendicular à direção
           de visão e ao vetor "direita", considerando elevação).
        3. Desloca self.alvo por: -dx * direita + dy * cima,
           escalado pelo inverso do zoom.

        Parâmetros:
            dx_tela (float): Delta horizontal em pixels (positivo → direita).
            dy_tela (float): Delta vertical em pixels (positivo → baixo).
        """
        # Vetor "direita" da câmera (no plano XZ, rotacionado pelo azimute)
        ca = math.cos(self.azimute)
        sa = math.sin(self.azimute)
        direita = np.array([ca, 0, -sa])

        # Vetor "cima" da câmera (depende da elevação)
        ce = math.cos(self.elevacao)
        se = math.sin(self.elevacao)
        # Frente da câmera (direção de visão)
        frente = np.array([sa * ce, -se, ca * ce])
        cima = np.cross(direita, frente)

        fator = 1.0 / self.zoom
        self.alvo -= direita * dx_tela * fator
        self.alvo += cima * dy_tela * fator

    def projetar_direcao(
        self, origem: np.ndarray, direcao: np.ndarray, comprimento: float
    ) -> Tuple[int, int]:
        """
        Projeta uma direção a partir de uma origem 3D para a tela.
        Retorna apenas o ponto 2D final.
        """
        ponto_fim = origem + direcao * comprimento
        (sx, sy), _ = self.projetar(ponto_fim)
        return (sx, sy)


# ──────────────────────────────────────────────────────────────────────────────
# Botão de Interface
# ──────────────────────────────────────────────────────────────────────────────
class Botao:
    """
    Botão clicável na interface.

    Atributos:
        rect: Retângulo de posição/tamanho.
        texto: Texto exibido.
        cor: Cor de fundo.
        ativo: Se habilitado.
    """

    def __init__(self, x, y, largura, altura, texto, cor, cor_hover=None):
        self.rect = pygame.Rect(x, y, largura, altura)
        self.texto = texto
        self.cor = cor
        self.cor_hover = cor_hover or tuple(min(c + 30, 255) for c in cor)
        self.ativo = True
        self._hover = False

    def atualizar_hover(self, pos_mouse):
        self._hover = self.rect.collidepoint(pos_mouse) and self.ativo

    def foi_clicado(self, pos_mouse):
        return self.rect.collidepoint(pos_mouse) and self.ativo

    def desenhar(self, tela, fonte):
        cor = self.cor_hover if self._hover else self.cor
        if not self.ativo:
            cor = CINZA_MEDIO
        pygame.draw.rect(tela, cor, self.rect, border_radius=8)
        pygame.draw.rect(tela, BRANCO, self.rect, width=2, border_radius=8)
        texto_surf = fonte.render(self.texto, True, BRANCO)
        texto_rect = texto_surf.get_rect(center=self.rect.center)
        tela.blit(texto_surf, texto_rect)


# ──────────────────────────────────────────────────────────────────────────────
# Campo de Texto para Entrada de Coordenadas
# ──────────────────────────────────────────────────────────────────────────────
class CampoTexto:
    """
    Campo de entrada de texto numérico para coordenadas 3D.

    Suporta:
      - Clique para focar/desfocar
      - Digitação de números, ponto e sinal negativo
      - Backspace para apagar
      - Enter/Tab para confirmar
      - Cursor piscante quando ativo
    """

    def __init__(self, x, y, largura, altura, valor_padrao="0"):
        self.rect = pygame.Rect(x, y, largura, altura)
        self.texto = valor_padrao
        self.ativo = False

    def processar_evento(self, evento) -> bool:
        """
        Processa um evento Pygame. Retorna True se o evento foi consumido.
        """
        if evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            antes = self.ativo
            self.ativo = self.rect.collidepoint(evento.pos)
            if self.ativo:
                return True
            return antes  # consumiu se desativou

        if evento.type == pygame.KEYDOWN and self.ativo:
            if evento.key == pygame.K_BACKSPACE:
                self.texto = self.texto[:-1]
            elif evento.key in (pygame.K_RETURN, pygame.K_TAB):
                self.ativo = False
            elif evento.unicode in "0123456789.-+" and len(self.texto) < 8:
                self.texto += evento.unicode
            return True
        return False

    def obter_valor(self) -> float:
        """Retorna o valor numérico do campo (0.0 se inválido)."""
        try:
            return float(self.texto)
        except ValueError:
            return 0.0

    def definir_valor(self, valor: float):
        """Define o texto do campo a partir de um float."""
        self.texto = f"{valor:.0f}"

    def desenhar(self, tela, fonte):
        """Desenha o campo na tela."""
        cor_borda = AMARELO if self.ativo else CINZA_MEDIO
        pygame.draw.rect(tela, (30, 30, 35), self.rect)
        pygame.draw.rect(tela, cor_borda, self.rect, 2, border_radius=3)
        txt_display = self.texto
        if self.ativo and int(time.time() * 2) % 2:
            txt_display += "|"
        surf = fonte.render(txt_display, True, BRANCO)
        tela.blit(surf, (self.rect.x + 4, self.rect.y + 3))


# ──────────────────────────────────────────────────────────────────────────────
# Barra de Zoom (Slider)
# ──────────────────────────────────────────────────────────────────────────────
class BarraZoom:
    """
    Slider horizontal para controle de zoom da câmera.

    A posição do cursor é mapeada linearmente entre zoom_min e zoom_max.
    O usuário arrasta o cursor com o botão esquerdo.
    """

    def __init__(self, x, y, largura, altura, zoom_min=0.5, zoom_max=6.0):
        self.rect = pygame.Rect(x, y, largura, altura)
        self.zoom_min = zoom_min
        self.zoom_max = zoom_max
        self.arrastando = False

    def _zoom_para_posicao(self, zoom):
        """Converte valor de zoom para posição X do cursor."""
        t = (zoom - self.zoom_min) / (self.zoom_max - self.zoom_min)
        return self.rect.x + int(t * self.rect.width)

    def _posicao_para_zoom(self, px):
        """Converte posição X do cursor para valor de zoom."""
        t = (px - self.rect.x) / self.rect.width
        t = max(0.0, min(1.0, t))
        return self.zoom_min + t * (self.zoom_max - self.zoom_min)

    def processar_evento(self, evento, camera) -> bool:
        """Processa evento de mouse. Retorna True se consumiu."""
        if evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            # Área expandida vertical para facilitar o clique
            area = self.rect.inflate(0, 10)
            if area.collidepoint(evento.pos):
                self.arrastando = True
                camera.zoom = self._posicao_para_zoom(evento.pos[0])
                return True

        elif evento.type == pygame.MOUSEMOTION and self.arrastando:
            camera.zoom = self._posicao_para_zoom(evento.pos[0])
            return True

        elif evento.type == pygame.MOUSEBUTTONUP and evento.button == 1:
            if self.arrastando:
                self.arrastando = False
                return True
        return False

    def desenhar(self, tela, fonte, zoom_atual):
        """Desenha a barra de zoom com cursor e rótulo."""
        # Trilho
        trilho_y = self.rect.y + self.rect.height // 2
        pygame.draw.line(
            tela, CINZA_MEDIO,
            (self.rect.x, trilho_y),
            (self.rect.x + self.rect.width, trilho_y), 2
        )
        # Cursor
        cx = self._zoom_para_posicao(zoom_atual)
        pygame.draw.circle(tela, AMARELO, (cx, trilho_y), 7)
        pygame.draw.circle(tela, BRANCO, (cx, trilho_y), 7, 2)
        # Rótulo
        lbl = fonte.render(f"Zoom: {zoom_atual:.1f}x", True, CINZA_CLARO)
        tela.blit(lbl, (self.rect.x + self.rect.width + 8, self.rect.y))


# ──────────────────────────────────────────────────────────────────────────────
# Classe Principal de Renderização 3D
# ──────────────────────────────────────────────────────────────────────────────
class Renderizador:
    """
    Renderiza o braço robótico 3D com projeção ortográfica e câmera orbital.

    Responsabilidades:
      - Projetar coordenadas 3D para a tela 2D
      - Desenhar grade no chão, eixos XYZ
      - Desenhar elos, juntas, linhas pontilhadas, arcos e rótulos
      - Desenhar painel lateral com informações
      - Gerenciar botões
    """

    def __init__(self):
        pygame.font.init()
        self.fonte = pygame.font.SysFont("monospace", TAMANHO_FONTE)
        self.fonte_titulo = pygame.font.SysFont("monospace", TAMANHO_FONTE_TITULO, bold=True)
        self.fonte_pequena = pygame.font.SysFont("monospace", 12)

        self.camera = Camera()

        # Botões
        btn_y = ALTURA_TELA - 55
        self.btn_gravar = Botao(PAINEL_X + 15, btn_y, 130, 38, "GRAVAR", VERDE)
        self.btn_parar = Botao(PAINEL_X + 155, btn_y, 130, 38, "PARAR", VERMELHO)
        self.btn_parar.ativo = False
        self.btn_reset = Botao(PAINEL_X + 15, btn_y - 48, 270, 34, "RESETAR BRACO", AZUL)
        self.btn_reset_vista = Botao(PAINEL_X + 15, btn_y - 86, 270, 34, "RESETAR VISTA", (100, 140, 180))

        # ── Campos de coordenadas de destino ────────────────────────
        # Posições iniciais (serão ajustadas no desenho do painel)
        cx = PAINEL_X + 12
        self.campo_x = CampoTexto(cx + 18, 0, 72, 20, "0")
        self.campo_y = CampoTexto(cx + 18 + 90, 0, 72, 20, "0")
        self.campo_z = CampoTexto(cx + 18 + 180, 0, 72, 20, "0")
        self.campos = [self.campo_x, self.campo_y, self.campo_z]
        self.btn_mover = Botao(cx, 0, 120, 28, "MOVER", (180, 100, 30))
        self._status_ik = ""
        self._cor_status_ik = CINZA_CLARO

        # ── Botões de DoF (adicionar/remover junta) ──────────────
        self.btn_dof_menos = Botao(PAINEL_X + 15, 0, 30, 22, "-", VERMELHO)
        self.btn_dof_mais = Botao(PAINEL_X + 15 + 240, 0, 30, 22, "+", VERDE)

        # ── Barra de Zoom abaixo do canvas ───────────────────
        zoom_y = ALTURA_TELA - BARRA_ZOOM_ALTURA + 7
        self.barra_zoom = BarraZoom(
            80, zoom_y, PAINEL_X - 160, 16
        )

        # ── Gizmo de navegação (eixos interativos) ────────────
        self._gizmo_centro = (60, ALTURA_TELA - BARRA_ZOOM_ALTURA - 60)
        self._gizmo_raio = 50
        self._gizmo_arrastando = None  # None ou 'X','Y','Z'

        log.info(
            f"Renderizador 3D inicializado | "
            f"tela={LARGURA_TELA}x{ALTURA_TELA} | "
            f"camera_az={math.degrees(self.camera.azimute):.0f}° "
            f"el={math.degrees(self.camera.elevacao):.0f}°"
        )

    # ── Desenho de Primitivas ────────────────────────────────────────────

    def _linha_pontilhada_2d(self, tela, inicio, fim, cor, espaco=6, largura=1):
        """Desenha linha pontilhada entre dois pontos 2D na tela."""
        x1, y1 = inicio
        x2, y2 = fim
        dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if dist < 1:
            return
        dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
        pos = 0
        desenhar = True
        while pos < dist:
            prox = min(pos + espaco, dist)
            if desenhar:
                p1 = (int(x1 + dx * pos), int(y1 + dy * pos))
                p2 = (int(x1 + dx * prox), int(y1 + dy * prox))
                pygame.draw.line(tela, cor, p1, p2, largura)
            desenhar = not desenhar
            pos = prox

    def _arco_3d(self, tela, centro_3d, eixo_mundo, dir_ref, angulo, raio, cor):
        """
        Desenha um arco 3D projetado na tela mostrando o ângulo de rotação.

        Algoritmo (Rodrigues):
        ----------------------
        Para cada ponto no arco (0 a ângulo):
          1. Usa a fórmula de Rodrigues para rodar dir_ref em torno de eixo_mundo.
          2. Calcula o ponto 3D: centro + raio × direção_rodada.
          3. Projeta para 2D.
          4. Conecta os pontos com linhas.

        Fórmula de Rodrigues:
          v_rot = v·cos(θ) + (k × v)·sin(θ) + k·(k·v)·(1-cos(θ))
          onde k é o eixo de rotação unitário, v é o vetor, θ é o ângulo.
        """
        if abs(angulo) < 0.01:
            return

        num_seg = max(8, int(abs(angulo) / math.pi * 30))
        pontos_2d = []
        k = eixo_mundo  # eixo unitário

        for i in range(num_seg + 1):
            t = i / num_seg
            a = t * angulo

            # Fórmula de Rodrigues
            ca, sa = math.cos(a), math.sin(a)
            v = dir_ref
            v_rot = v * ca + np.cross(k, v) * sa + k * np.dot(k, v) * (1 - ca)

            ponto_3d = centro_3d + v_rot * raio
            (sx, sy), _ = self.camera.projetar(ponto_3d)
            pontos_2d.append((sx, sy))

        if len(pontos_2d) > 1:
            pygame.draw.lines(tela, cor, False, pontos_2d, 2)

    # ── Grade e Eixos ────────────────────────────────────────────────────

    def _desenhar_grade_chao(self, tela):
        """
        Desenha uma grade no plano Y=0 (chão) para referência espacial 3D.
        A grade tem linhas ao longo dos eixos X e Z.
        """
        cor_grade = (35, 35, 40)
        extensao = 300
        espaco = 50

        for i in range(-extensao, extensao + 1, espaco):
            # Linhas paralelas ao eixo X (variando Z)
            p1_3d = np.array([float(-extensao), 0, float(i)])
            p2_3d = np.array([float(extensao), 0, float(i)])
            (sx1, sy1), _ = self.camera.projetar(p1_3d)
            (sx2, sy2), _ = self.camera.projetar(p2_3d)
            if 0 <= sx1 < PAINEL_X or 0 <= sx2 < PAINEL_X:
                pygame.draw.line(tela, cor_grade, (sx1, sy1), (sx2, sy2), 1)

            # Linhas paralelas ao eixo Z (variando X)
            p1_3d = np.array([float(i), 0, float(-extensao)])
            p2_3d = np.array([float(i), 0, float(extensao)])
            (sx1, sy1), _ = self.camera.projetar(p1_3d)
            (sx2, sy2), _ = self.camera.projetar(p2_3d)
            if 0 <= sx1 < PAINEL_X or 0 <= sx2 < PAINEL_X:
                pygame.draw.line(tela, cor_grade, (sx1, sy1), (sx2, sy2), 1)

    def _desenhar_eixos_mundo(self, tela):
        """
        Desenha os eixos X (vermelho), Y (verde), Z (azul) na origem.
        Comprimento: 60 unidades. Ajuda a entender a orientação 3D.
        """
        origem = np.array([0.0, 0.0, 0.0])
        comp = 60.0
        eixos = [
            (np.array([comp, 0, 0]), VERMELHO_EIXO, "X"),
            (np.array([0, comp, 0]), VERDE_EIXO, "Y"),
            (np.array([0, 0, comp]), AZUL_EIXO, "Z"),
        ]
        (ox, oy), _ = self.camera.projetar(origem)

        for direcao, cor, nome in eixos:
            (ex, ey), _ = self.camera.projetar(direcao)
            pygame.draw.line(tela, cor, (ox, oy), (ex, ey), 2)
            label = self.fonte_pequena.render(nome, True, cor)
            tela.blit(label, (ex + 3, ey - 6))

    # ── Desenho do Braço ─────────────────────────────────────────────────

    def _desenhar_braco(self, tela, braco, resultado, junta_sel=-1):
        """
        Desenha o braço robótico 3D completo com todas as anotações.

        Para cada junta desenha:
          1. Elo (linha colorida entre juntas)
          2. Linha pontilhada de referência (direção se ângulo = 0°)
          3. Pequena linha no eixo de rotação da junta
          4. Arco mostrando o ângulo atual
          5. Rótulo com eixo e ângulo em graus
          6. Círculo da junta (com destaque se selecionada)
        """
        posicoes = resultado.posicoes
        dados = resultado.dados_juntas

        for i, junta in enumerate(braco.juntas):
            pos_ini_3d = posicoes[i]
            pos_fim_3d = posicoes[i + 1]
            dj = dados[i]

            # Projeções 2D
            (sx1, sy1), z1 = self.camera.projetar(pos_ini_3d)
            (sx2, sy2), z2 = self.camera.projetar(pos_fim_3d)

            # ── 1. Elo ────────────────────────────────────────────────
            pygame.draw.line(tela, junta.cor, (sx1, sy1), (sx2, sy2), LARGURA_ELO)

            # ── 2. Linha pontilhada de referência (direção se θ=0) ───
            ref_comp = junta.comprimento_elo * 0.6
            ref_fim_3d = dj.posicao + dj.direcao_referencia * ref_comp
            (rx, ry), _ = self.camera.projetar(ref_fim_3d)
            cor_ref = tuple(max(40, c // 2) for c in junta.cor)
            self._linha_pontilhada_2d(tela, (sx1, sy1), (rx, ry), cor_ref, 5, 1)

            # ── 3. Linha do eixo de rotação da junta ─────────────────
            eixo_comp = 20.0
            eixo_fim = self.camera.projetar_direcao(dj.posicao, dj.eixo_mundo, eixo_comp)
            eixo_ini = self.camera.projetar_direcao(dj.posicao, -dj.eixo_mundo, eixo_comp)
            # Cor baseada no eixo: X=vermelho, Y=verde, Z=azul
            cores_eixo = {"X": VERMELHO_EIXO, "Y": VERDE_EIXO, "Z": AZUL_EIXO}
            cor_eixo = cores_eixo.get(junta.eixo.value, CINZA_CLARO)
            self._linha_pontilhada_2d(tela, eixo_ini, eixo_fim, cor_eixo, 4, 1)

            # ── 4. Arco do ângulo ────────────────────────────────────
            raio_arco = min(20, junta.comprimento_elo * 0.3)
            self._arco_3d(
                tela, dj.posicao, dj.eixo_mundo,
                dj.direcao_referencia, junta.angulo,
                raio_arco, junta.cor,
            )

            # ── 5. Rótulo (usa número do usuário: J1=ponta, J7=base) ────
            num_usr = braco.indice_para_numero_usuario(i)
            angulo_g = math.degrees(junta.angulo)
            rotulo = f"J{num_usr}({junta.eixo.value}):{angulo_g:+.0f}"
            offset_y = -18 if i % 2 == 0 else 14
            txt = self.fonte_pequena.render(rotulo, True, junta.cor)
            tela.blit(txt, (sx1 - txt.get_width() // 2, sy1 + offset_y))

        # ── Juntas (desenhadas por cima) ─────────────────────────────
        for i in range(len(posicoes)):
            (px, py), depth = self.camera.projetar(posicoes[i])

            if i == 0:
                # Base: quadrado
                pygame.draw.rect(tela, CINZA_CLARO, (px - 12, py - 4, 24, 16), border_radius=3)
                pygame.draw.rect(tela, BRANCO, (px - 12, py - 4, 24, 16), 2, border_radius=3)
            elif i <= len(braco.juntas):
                junta_idx = i - 1
                raio = RAIO_JUNTA

                # Destaque se selecionada
                if junta_idx == junta_sel:
                    pygame.draw.circle(tela, AMARELO, (px, py), RAIO_SELECAO, 3)
                    raio = RAIO_JUNTA + 2

                cor_j = braco.juntas[junta_idx].cor
                pygame.draw.circle(tela, cor_j, (px, py), raio)
                pygame.draw.circle(tela, BRANCO, (px, py), raio, 2)

        # ── Efetuador ────────────────────────────────────────────────
        (ex, ey), _ = self.camera.projetar(posicoes[-1])
        pygame.draw.circle(tela, AMARELO, (ex, ey), 5)
        pygame.draw.circle(tela, BRANCO, (ex, ey), 5, 2)
        pygame.draw.line(tela, AMARELO, (ex - 8, ey), (ex + 8, ey), 1)
        pygame.draw.line(tela, AMARELO, (ex, ey - 8), (ex, ey + 8), 1)

    # ── Painel Lateral ───────────────────────────────────────────────────

    def _desenhar_painel(self, tela, braco, resultado, gravando,
                         frames_gravados, junta_sel, pos_mouse):
        """Desenha o painel lateral com informações e botões."""
        # Fundo
        pygame.draw.rect(tela, (25, 25, 30), (PAINEL_X, 0, PAINEL_LARGURA, ALTURA_TELA))
        pygame.draw.line(tela, CINZA_MEDIO, (PAINEL_X, 0), (PAINEL_X, ALTURA_TELA), 2)

        x = PAINEL_X + 12
        y = 10

        # Título dinâmico com contador DoF
        n_dof = len(braco.juntas)
        tela.blit(self.fonte_titulo.render(f"Braco Robotico {n_dof}-DOF", True, BRANCO), (x, y))
        y += 28
        # Botões [−] DoF [+]
        self.btn_dof_menos.rect.x = x
        self.btn_dof_menos.rect.y = y
        self.btn_dof_menos.atualizar_hover(pos_mouse)
        self.btn_dof_menos.desenhar(tela, self.fonte)
        dof_txt = self.fonte.render(f"DoF: {n_dof}", True, AMARELO)
        dof_tx = x + 38
        tela.blit(dof_txt, (dof_tx, y + 2))
        self.btn_dof_mais.rect.x = dof_tx + dof_txt.get_width() + 8
        self.btn_dof_mais.rect.y = y
        self.btn_dof_mais.atualizar_hover(pos_mouse)
        self.btn_dof_mais.desenhar(tela, self.fonte)
        y += 28
        pygame.draw.line(tela, CINZA_MEDIO, (x, y), (PAINEL_X + PAINEL_LARGURA - 12, y), 1)
        y += 10

        # Tabela: Junta | Eixo | Ângulo
        cab = self.fonte_pequena.render("JUNTA       EIXO   ANGULO", True, CINZA_CLARO)
        tela.blit(cab, (x, y))
        y += 18

        # Exibe na ordem do usuário: J1 (ponta) primeiro, JN (base) por último
        n_juntas = len(braco.juntas)
        for num_usr in range(1, n_juntas + 1):
            idx = braco.numero_usuario_para_indice(num_usr)
            junta = braco.juntas[idx]
            angulo = math.degrees(junta.angulo)
            cor = AMARELO if idx == junta_sel else junta.cor
            nome_c = f"J{num_usr}"
            texto = f"{nome_c}  {junta.eixo.value:>5}  {angulo:>+7.1f} deg"
            tela.blit(self.fonte.render(texto, True, cor), (x, y))

            # Mini barra
            bx = x + 230
            bw = int((angulo + 180) / 360 * 50)
            pygame.draw.rect(tela, CINZA_MEDIO, (bx, y + 2, 50, 10))
            pygame.draw.rect(tela, junta.cor, (bx, y + 2, max(0, bw), 10))
            y += 20

        y += 5
        pygame.draw.line(tela, CINZA_MEDIO, (x, y), (PAINEL_X + PAINEL_LARGURA - 12, y), 1)
        y += 10

        # Efetuador 3D
        ef = resultado.posicoes[-1]
        tela.blit(self.fonte.render(
            f"Efet: ({ef[0]:.0f},{ef[1]:.0f},{ef[2]:.0f})", True, AMARELO
        ), (x, y))
        y += 20

        # ── Destino (entrada de coordenadas) ──────────────────────
        tela.blit(self.fonte_pequena.render("DESTINO:", True, LARANJA), (x, y))
        y += 16
        # Campos X, Y, Z lado a lado
        rotulos = [("X:", self.campo_x), ("Y:", self.campo_y), ("Z:", self.campo_z)]
        cx = x
        for rotulo, campo in rotulos:
            tela.blit(self.fonte_pequena.render(rotulo, True, CINZA_CLARO), (cx, y + 3))
            campo.rect.x = cx + 16
            campo.rect.y = y
            campo.desenhar(tela, self.fonte_pequena)
            cx += 90
        y += 24
        # Botão MOVER + status
        self.btn_mover.rect.x = x
        self.btn_mover.rect.y = y
        self.btn_mover.atualizar_hover(pos_mouse)
        self.btn_mover.desenhar(tela, self.fonte_pequena)
        if self._status_ik:
            cor_st = self._cor_status_ik
            tela.blit(self.fonte_pequena.render(self._status_ik, True, cor_st), (x + 130, y + 7))
        y += 32
        pygame.draw.line(tela, CINZA_MEDIO, (x, y), (PAINEL_X + PAINEL_LARGURA - 12, y), 1)
        y += 8

        # Camera
        az_g = math.degrees(self.camera.azimute)
        el_g = math.degrees(self.camera.elevacao)
        tela.blit(self.fonte_pequena.render(
            f"Cam: az={az_g:.0f} el={el_g:.0f} zm={self.camera.zoom:.1f}",
            True, CINZA_CLARO
        ), (x, y))
        y += 18
        tela.blit(self.fonte_pequena.render(
            f"Mouse: ({pos_mouse[0]}, {pos_mouse[1]})", True, CINZA_CLARO
        ), (x, y))
        y += 22

        pygame.draw.line(tela, CINZA_MEDIO, (x, y), (PAINEL_X + PAINEL_LARGURA - 12, y), 1)
        y += 10

        # Gravação
        if gravando:
            pisca = int(time.time() * 2) % 2 == 0
            cor_s = VERMELHO if pisca else LARANJA
            tela.blit(self.fonte.render(f"GRAVANDO ({frames_gravados})", True, cor_s), (x, y))
        else:
            tela.blit(self.fonte.render("Parado", True, CINZA_CLARO), (x, y))
        y += 25

        pygame.draw.line(tela, CINZA_MEDIO, (x, y), (PAINEL_X + PAINEL_LARGURA - 12, y), 1)
        y += 10

        # Instruções (compactas)
        instrucoes = [
            ("Esq:junta Dir:cam Meio:pan", CINZA_CLARO),
            ("Scroll:motor  Shift+Dir:pan", CINZA_CLARO),
            ("R=Reset G=Gravar S=Parar", CINZA_CLARO),
            ("1-9=Junta Setas=Angulo", CINZA_CLARO),
        ]
        for txt, cor in instrucoes:
            tela.blit(self.fonte_pequena.render(txt, True, cor), (x, y))
            y += 16

        # Botões
        for btn in (self.btn_reset_vista, self.btn_gravar, self.btn_parar, self.btn_reset):
            btn.atualizar_hover(pos_mouse)
            btn.desenhar(tela, self.fonte)

    # ── Campos de Texto (coordenadas destino) ────────────────────────────

    def algum_campo_ativo(self) -> bool:
        """Retorna True se algum campo de texto está com foco."""
        return any(c.ativo for c in self.campos)

    def processar_evento_campos(self, evento) -> bool:
        """
        Encaminha evento para os campos de texto.
        Suporta Tab para navegar entre campos.
        Retorna True se o evento foi consumido.
        """
        # Tab navega entre campos
        if evento.type == pygame.KEYDOWN and evento.key == pygame.K_TAB:
            for i, campo in enumerate(self.campos):
                if campo.ativo:
                    campo.ativo = False
                    prox = (i + 1) % len(self.campos)
                    self.campos[prox].ativo = True
                    return True

        for campo in self.campos:
            if campo.processar_evento(evento):
                return True
        return False

    def definir_status_ik(self, mensagem: str, sucesso: bool = True):
        """Define a mensagem de status da cinemática inversa."""
        self._status_ik = mensagem
        self._cor_status_ik = VERDE if sucesso else VERMELHO

    # ── Gizmo de Navegação (eixos interativos) ───────────────────────────

    def _desenhar_gizmo(self, tela, pos_mouse):
        """
        Desenha um gizmo de navegação 3D no canto inferior esquerdo.

        O gizmo mostra 3 eixos projetados (X, Y, Z) que o usuário pode
        arrastar para fazer pan da vista na direção correspondente.
        Destaca o eixo sob o mouse.
        """
        cx, cy = self._gizmo_centro
        comp = self._gizmo_raio

        # Calcula pontas dos eixos projetados na orientação da câmera
        eixos_info = self._gizmo_eixos_projetados()

        # Fundo semi-transparente
        pygame.draw.circle(tela, (35, 35, 40), (cx, cy), comp + 5)
        pygame.draw.circle(tela, CINZA_MEDIO, (cx, cy), comp + 5, 1)

        # Detecta eixo sob o mouse
        hover = self._gizmo_detectar_eixo(pos_mouse)

        for nome, (ex, ey), cor in eixos_info:
            largura = 3 if nome == hover or nome == self._gizmo_arrastando else 2
            cor_eixo = tuple(min(255, c + 60) for c in cor) if nome == hover else cor
            pygame.draw.line(tela, cor_eixo, (cx, cy), (ex, ey), largura)
            # Ponta (seta)
            pygame.draw.circle(tela, cor_eixo, (ex, ey), 5 if nome == hover else 4)
            # Rótulo
            lbl = self.fonte_pequena.render(nome, True, cor_eixo)
            tela.blit(lbl, (ex + 5, ey - 6))

        # Centro
        pygame.draw.circle(tela, CINZA_CLARO, (cx, cy), 3)

    def _gizmo_eixos_projetados(self):
        """Retorna pontas dos 3 eixos do gizmo projetados na orientação da câmera."""
        cx, cy = self._gizmo_centro
        comp = self._gizmo_raio
        ca = math.cos(-self.camera.azimute)
        sa = math.sin(-self.camera.azimute)
        ce = math.cos(-self.camera.elevacao)
        se = math.sin(-self.camera.elevacao)

        eixos_3d = [
            ("X", np.array([1.0, 0.0, 0.0]), VERMELHO_EIXO),
            ("Y", np.array([0.0, 1.0, 0.0]), VERDE_EIXO),
            ("Z", np.array([0.0, 0.0, 1.0]), AZUL_EIXO),
        ]
        resultado = []
        for nome, d, cor in eixos_3d:
            # Rotação azimute (Y)
            x1 = d[0] * ca + d[2] * sa
            y1 = d[1]
            z1 = -d[0] * sa + d[2] * ca
            # Rotação elevação (X)
            x2 = x1
            y2 = y1 * ce - z1 * se
            # Projeção ortográfica no gizmo
            ex = cx + int(x2 * comp)
            ey = cy - int(y2 * comp)
            resultado.append((nome, (ex, ey), cor))
        return resultado

    def _gizmo_detectar_eixo(self, pos_mouse) -> str:
        """
        Retorna o nome do eixo ('X', 'Y' ou 'Z') sob o mouse, ou ''.

        Verifica a distância do mouse ao segmento de cada eixo do gizmo.
        """
        mx, my = pos_mouse
        cx, cy = self._gizmo_centro
        eixos = self._gizmo_eixos_projetados()

        melhor = ''
        melhor_dist = 12.0  # Raio de tolerância em pixels
        for nome, (ex, ey), _ in eixos:
            # Distância ponto-segmento
            dx_seg, dy_seg = ex - cx, ey - cy
            seg_len2 = dx_seg * dx_seg + dy_seg * dy_seg
            if seg_len2 < 1:
                continue
            t = max(0.0, min(1.0, ((mx - cx) * dx_seg + (my - cy) * dy_seg) / seg_len2))
            proj_x = cx + t * dx_seg
            proj_y = cy + t * dy_seg
            dist = math.sqrt((mx - proj_x) ** 2 + (my - proj_y) ** 2)
            if dist < melhor_dist:
                melhor_dist = dist
                melhor = nome
        return melhor

    def gizmo_processar_evento(self, evento) -> bool:
        """
        Processa evento de mouse no gizmo. Retorna True se consumiu.

        Ao arrastar um eixo do gizmo, faz pan da câmera na direção
        3D do eixo arrastado.
        """
        if evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            eixo = self._gizmo_detectar_eixo(evento.pos)
            if eixo:
                self._gizmo_arrastando = eixo
                return True

        elif evento.type == pygame.MOUSEMOTION and self._gizmo_arrastando:
            dx, dy = evento.rel
            # Magnitude do movimento na tela
            mag = math.sqrt(dx * dx + dy * dy)
            if mag < 0.5:
                return True
            # Direção do eixo selecionado no mundo
            direcao = {"X": np.array([1.0, 0.0, 0.0]),
                       "Y": np.array([0.0, 1.0, 0.0]),
                       "Z": np.array([0.0, 0.0, 1.0])}[self._gizmo_arrastando]
            # Projeta na tela para saber o sentido
            eixos = self._gizmo_eixos_projetados()
            for nome, (ex, ey), _ in eixos:
                if nome == self._gizmo_arrastando:
                    cx, cy = self._gizmo_centro
                    ax_dx, ax_dy = ex - cx, ey - cy
                    ax_len = math.sqrt(ax_dx * ax_dx + ax_dy * ax_dy)
                    if ax_len < 1:
                        return True
                    # Produto escalar do delta do mouse com a direção do eixo projetado
                    dot = (dx * ax_dx + dy * ax_dy) / ax_len
                    fator = dot / self.camera.zoom
                    self.camera.alvo -= direcao * fator
                    return True
            return True

        elif evento.type == pygame.MOUSEBUTTONUP and evento.button == 1:
            if self._gizmo_arrastando:
                self._gizmo_arrastando = None
                return True

        # ── Scroll sobre eixo do gizmo: orbitar câmera ────────────
        elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button in (4, 5):
            eixo = self._gizmo_detectar_eixo(evento.pos)
            if eixo:
                passo = math.radians(5)  # 5° por tick
                sinal = 1 if evento.button == 4 else -1
                if eixo == "Y":
                    # Rotação horizontal (azimute)
                    self.camera.azimute += sinal * passo
                elif eixo == "X":
                    # Rotação vertical (elevação)
                    self.camera.elevacao = max(
                        math.radians(-89),
                        min(math.radians(89),
                            self.camera.elevacao + sinal * passo),
                    )
                elif eixo == "Z":
                    # Rotação composta: ajusta azimute + elevação
                    self.camera.azimute += sinal * passo * 0.7
                    self.camera.elevacao = max(
                        math.radians(-89),
                        min(math.radians(89),
                            self.camera.elevacao + sinal * passo * 0.7),
                    )
                return True

        return False

    # ── Detecção de Junta sob o Mouse ────────────────────────────────────

    def encontrar_junta_proxima(self, braco, resultado, pos_mouse, raio=25.0):
        """
        Encontra a junta mais próxima do mouse na projeção 2D.

        Projeta cada junta 3D para 2D e calcula distância euclidiana
        ao ponteiro do mouse.

        Parâmetros:
            braco: Modelo do braço.
            resultado: ResultadoCinematica com posições 3D.
            pos_mouse: Posição (x, y) do mouse na tela.
            raio: Raio de detecção em pixels.

        Retorna:
            int: Índice da junta (-1 se nenhuma dentro do raio).
        """
        menor_dist = float("inf")
        junta_idx = -1
        mx, my = pos_mouse

        for i in range(1, len(resultado.posicoes)):
            (sx, sy), _ = self.camera.projetar(resultado.posicoes[i])
            dist = math.sqrt((sx - mx) ** 2 + (sy - my) ** 2)
            if dist < menor_dist and dist < raio:
                menor_dist = dist
                junta_idx = i - 1

        return junta_idx

    def calcular_delta_angulo(self, braco, resultado, junta_idx, delta_mouse):
        """
        Calcula a variação de ângulo baseada no movimento do mouse.

        Algoritmo:
        ----------
        1. Projeta o eixo de rotação da junta na tela 2D.
        2. Calcula a direção perpendicular ao eixo projetado.
        3. Projeta o delta do mouse nessa perpendicular.
        4. Converte para variação angular.

        Isso garante que mover o mouse perpendicular ao eixo projetado
        produz a rotação esperada, independente do ângulo da câmera.

        Parâmetros:
            braco: Modelo do braço.
            resultado: ResultadoCinematica.
            junta_idx: Índice da junta selecionada.
            delta_mouse: (dx, dy) movimento do mouse.

        Retorna:
            float: Variação de ângulo em radianos.
        """
        dj = resultado.dados_juntas[junta_idx]

        # Projeta dois pontos do eixo para a tela
        (sx1, sy1), _ = self.camera.projetar(dj.posicao)
        (sx2, sy2), _ = self.camera.projetar(dj.posicao + dj.eixo_mundo * 50)

        # Direção do eixo na tela
        ax_dx = sx2 - sx1
        ax_dy = sy2 - sy1
        ax_len = math.sqrt(ax_dx ** 2 + ax_dy ** 2)

        if ax_len < 1:
            # Eixo aponta diretamente para/contra a câmera — usar delta horizontal
            return delta_mouse[0] * 0.005

        # Normaliza
        ax_dx /= ax_len
        ax_dy /= ax_len

        # Perpendicular ao eixo na tela
        perp_x = -ax_dy
        perp_y = ax_dx

        # Projeta o delta do mouse na perpendicular
        projecao = delta_mouse[0] * perp_x + delta_mouse[1] * perp_y
        sensibilidade = 0.008

        return projecao * sensibilidade

    # ── Renderização Principal ───────────────────────────────────────────

    def renderizar(self, tela, braco, resultado=None, gravando=False,
                   frames_gravados=0, junta_sel=-1, pos_mouse=(0, 0)):
        """
        Renderiza um frame completo da aplicação 3D.

        Ordem de desenho:
          1. Fundo
          2. Grade no chão (Y=0)
          3. Eixos XYZ do mundo
          4. Braço robótico (elos, juntas, anotações)
          5. Painel lateral
        """
        if resultado is None:
            resultado = braco.cinematica_direta()

        tela.fill(CINZA_ESCURO)
        self._desenhar_grade_chao(tela)
        self._desenhar_eixos_mundo(tela)
        self._desenhar_braco(tela, braco, resultado, junta_sel)

        # ── Barra de zoom abaixo do canvas ────────────────────────
        bar_y = ALTURA_TELA - BARRA_ZOOM_ALTURA
        pygame.draw.rect(tela, (25, 25, 30), (0, bar_y, PAINEL_X, BARRA_ZOOM_ALTURA))
        pygame.draw.line(tela, CINZA_MEDIO, (0, bar_y), (PAINEL_X, bar_y), 1)
        self.barra_zoom.desenhar(tela, self.fonte_pequena, self.camera.zoom)

        # ── Gizmo de navegação ────────────────────────────────────
        self._desenhar_gizmo(tela, pos_mouse)

        self._desenhar_painel(
            tela, braco, resultado, gravando,
            frames_gravados, junta_sel, pos_mouse,
        )
