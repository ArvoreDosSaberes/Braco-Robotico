"""
🤖 Aplicação Principal — Simulador de Braço Robótico 3D com 7-DOF
=================================================================

Integra todos os componentes para a simulação interativa 3D:
  - Cinemática 3D do braço (cinematica.py)
  - Renderização com projeção ortográfica (renderizador.py)
  - Gravação de movimentos (gravador_csv.py)
  - Sistema de logging (logger_config.py)

Interação com o Mouse (3D)
--------------------------
  - Botão ESQUERDO: Seleciona e arrasta juntas do braço.
    O ângulo da junta muda proporcionalmente ao movimento do mouse
    perpendicular ao eixo de rotação projetado na tela.

  - Botão DIREITO: Gira a câmera orbital ao redor do braço.
    Movimento horizontal → azimute (rotação em Y).
    Movimento vertical → elevação (rotação em X).

  - SCROLL: Controla o zoom da câmera (aproximar/afastar).

Interação com o Teclado
------------------------
  - 1-7: Seleciona uma junta específica.
  - Setas ←/→: Ajusta o ângulo da junta selecionada (±2°).
  - R: Reseta o braço para a pose inicial.
  - G: Inicia gravação em CSV.
  - S: Para gravação.
  - ESC: Sai da aplicação.

Arquitetura do Game Loop
------------------------
  while rodando:
      1. PROCESSAR EVENTOS → Mouse, teclado, botões
      2. ATUALIZAR ESTADO  → Cinemática direta, detecção de hover, gravação
      3. RENDERIZAR        → Projeção 3D→2D, desenho na tela
      4. CONTROLAR FPS     → clock.tick(60)
"""

import math
import sys
import os

import numpy as np
import pygame

from src.cinematica import BracoRobotico
from src.gravador_csv import GravadorCSV
from src.logger_config import configurar_logger
from src.renderizador import (
    ALTURA_TELA,
    LARGURA_TELA,
    PAINEL_X,
    Renderizador,
)

log = configurar_logger("aplicacao")

FPS = 60
TITULO_JANELA = "Simulador de Braco Robotico 3D — 7-DOF"


class AplicacaoBracoRobotico:
    """
    Classe principal que gerencia o ciclo de vida da aplicação 3D.

    Responsabilidades:
      - Inicializar Pygame e subsistemas
      - Processar eventos de entrada (mouse 3D, teclado)
      - Coordenar câmera orbital
      - Gerenciar gravação de movimentos
    """

    def __init__(self):
        log.info("=" * 60)
        log.info("🚀 Iniciando Simulador de Braço Robótico 3D — 7-DOF")
        log.info("=" * 60)

        # ── Pygame ────────────────────────────────────────────────────
        pygame.init()
        self.tela = pygame.display.set_mode((LARGURA_TELA, ALTURA_TELA))
        pygame.display.set_caption(TITULO_JANELA)
        self.relogio = pygame.time.Clock()

        # ── Componentes ──────────────────────────────────────────────
        self.braco = BracoRobotico()
        self.renderizador = Renderizador()
        self.gravador = GravadorCSV()

        # ── Estado ───────────────────────────────────────────────────
        self.rodando: bool = True
        self.junta_selecionada: int = -1
        self.arrastando_junta: bool = False
        self.arrastando_camera: bool = False
        self.pan_camera: bool = False
        self.pos_mouse = (0, 0)
        self.pos_mouse_anterior = (0, 0)

        # Cache do resultado da cinemática (evita recálculo)
        self._resultado = self.braco.cinematica_direta()

        # ── Estado de animação (movimento suave até destino) ─────
        self.animando: bool = False
        self.angulos_inicio: list = []
        self.angulos_alvo: list = []
        self.frame_animacao: int = 0
        self.total_frames_animacao: int = 90  # 1.5s a 60fps

        # Preenche campos com posição atual do efetuador
        ef = self._resultado.posicoes[-1]
        self.renderizador.campo_x.definir_valor(ef[0])
        self.renderizador.campo_y.definir_valor(ef[1])
        self.renderizador.campo_z.definir_valor(ef[2])

        log.info(
            f"Aplicação 3D inicializada | fps={FPS} | "
            f"resolucao={LARGURA_TELA}x{ALTURA_TELA} | "
            f"juntas={len(self.braco.juntas)}"
        )

    def processar_eventos(self) -> None:
        """
        Processa eventos de entrada: teclado, mouse (esq/dir/scroll), botões.

        Mouse esquerdo: seleciona/arrasta juntas na projeção 2D.
        Mouse direito: orbita câmera.
        Scroll: zoom.
        """
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                self.rodando = False
                log.info("Evento QUIT recebido | encerrando")
                continue

            # Encaminha para gizmo, barra de zoom e campos de texto primeiro
            if self.renderizador.gizmo_processar_evento(evento):
                continue  # Evento consumido pelo gizmo de navegação
            if self.renderizador.barra_zoom.processar_evento(evento, self.renderizador.camera):
                continue  # Evento consumido pelo slider de zoom
            if self.renderizador.processar_evento_campos(evento):
                continue  # Evento consumido pelo campo

            if evento.type == pygame.KEYDOWN:
                # Se algum campo está ativo, não processa atalhos
                if not self.renderizador.algum_campo_ativo():
                    self._processar_tecla(evento.key)

            elif evento.type == pygame.MOUSEBUTTONDOWN:
                self._processar_mouse_down(evento)

            elif evento.type == pygame.MOUSEMOTION:
                self._processar_mouse_motion(evento)

            elif evento.type == pygame.MOUSEBUTTONUP:
                self._processar_mouse_up(evento)

    def _processar_tecla(self, tecla: int) -> None:
        """
        Processa atalhos de teclado.

        Teclas:
          ESC      → Sair
          R        → Resetar braço
          G        → Iniciar gravação
          S        → Parar gravação
          1-7      → Selecionar junta
          ←/→      → Ajustar ângulo da junta selecionada (±2°)
          ↑/↓      → Ajustar ângulo (±10° — passo maior)
        """
        if tecla == pygame.K_ESCAPE:
            self.rodando = False
            log.info("⌨️ ESC pressionado | encerrando")

        elif tecla == pygame.K_r:
            self.braco.resetar()
            self._atualizar_cinematica()

        elif tecla == pygame.K_g:
            self._iniciar_gravacao()

        elif tecla == pygame.K_s:
            self._parar_gravacao()

        # Seleção de junta por número (1-9, limitado ao número de juntas)
        # J1=ponta, JN=base
        elif pygame.K_1 <= tecla <= pygame.K_9:
            num_usr = tecla - pygame.K_1 + 1
            if num_usr <= len(self.braco.juntas):
                idx = self.braco.numero_usuario_para_indice(num_usr)
                self.junta_selecionada = idx
                log.info(
                    f"⌨️ Junta selecionada via teclado | "
                    f"J{num_usr} | idx_interno={idx} | "
                    f"nome={self.braco.juntas[idx].nome}"
                )

        # Ajuste fino de ângulo com setas
        elif tecla in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
            if 0 <= self.junta_selecionada < len(self.braco.juntas):
                passo = math.radians(2) if tecla in (pygame.K_LEFT, pygame.K_RIGHT) else math.radians(10)
                sinal = -1 if tecla in (pygame.K_LEFT, pygame.K_DOWN) else 1
                junta = self.braco.juntas[self.junta_selecionada]
                novo = junta.angulo + sinal * passo
                self.braco.definir_angulo(self.junta_selecionada, novo)
                self._atualizar_cinematica()
                log.debug(
                    f"⌨️ Ângulo ajustado | junta={junta.nome} | "
                    f"delta={math.degrees(sinal * passo):.1f}° | "
                    f"novo={math.degrees(junta.angulo):.1f}°"
                )

    def _processar_mouse_down(self, evento) -> None:
        """Processa pressionar botão do mouse."""
        # ── Botão esquerdo: selecionar junta ou clicar botão ─────────
        if evento.button == 1:
            pos = evento.pos

            # Verifica botões do painel
            if self.renderizador.btn_mover.foi_clicado(pos):
                self._mover_para_destino()
                return
            if self.renderizador.btn_gravar.foi_clicado(pos):
                self._iniciar_gravacao()
                return
            if self.renderizador.btn_parar.foi_clicado(pos):
                self._parar_gravacao()
                return
            if self.renderizador.btn_reset.foi_clicado(pos):
                self.animando = False
                self.braco.resetar()
                self._atualizar_cinematica()
                return
            if self.renderizador.btn_dof_mais.foi_clicado(pos):
                self.braco.adicionar_junta()
                self.junta_selecionada = -1
                self._atualizar_cinematica()
                return
            if self.renderizador.btn_dof_menos.foi_clicado(pos):
                self.braco.remover_junta()
                # Garante que seleção não aponte para junta inexistente
                if self.junta_selecionada >= len(self.braco.juntas):
                    self.junta_selecionada = -1
                self._atualizar_cinematica()
                return
            if self.renderizador.btn_reset_vista.foi_clicado(pos):
                self.renderizador.camera.resetar()
                log.info("🔄 Vista da câmera resetada para valores padrão")
                return

            # Cancela animação se clicar na área de desenho
            if self.animando:
                self.animando = False
                log.info("🎬 Animação cancelada pelo usuário")

            # Verifica juntas (apenas na área de desenho)
            if pos[0] < PAINEL_X:
                idx = self.renderizador.encontrar_junta_proxima(
                    self.braco, self._resultado, pos, raio=25.0
                )
                if idx >= 0:
                    self.junta_selecionada = idx
                    self.arrastando_junta = True
                    self.pos_mouse_anterior = pos
                    log.info(
                        f"🖱️ Junta selecionada | idx={idx} | "
                        f"nome={self.braco.juntas[idx].nome} | "
                        f"pos=({pos[0]}, {pos[1]})"
                    )

        # ── Botão do meio: iniciar pan da câmera ───────────────
        elif evento.button == 2:
            self.pan_camera = True
            self.pos_mouse_anterior = evento.pos
            log.debug("🖱️ Pan de câmera iniciado (botão do meio)")

        # ── Botão direito: rotação ou pan (Shift) ──────────────
        elif evento.button == 3:
            mods = pygame.key.get_mods()
            if mods & pygame.KMOD_SHIFT:
                self.pan_camera = True
                log.debug("🖱️ Pan de câmera iniciado (Shift+direito)")
            else:
                self.arrastando_camera = True
                log.debug("🖱️ Rotação de câmera iniciada")
            self.pos_mouse_anterior = evento.pos

        # ── Scroll: mover motor selecionado ────────────────────────────
        elif evento.button in (4, 5):
            idx = self.junta_selecionada
            if 0 <= idx < len(self.braco.juntas):
                passo = math.radians(3)  # 3° por tick de scroll
                sinal = 1 if evento.button == 4 else -1
                junta = self.braco.juntas[idx]
                self.braco.definir_angulo(idx, junta.angulo + sinal * passo)
                self._atualizar_cinematica()
                num_usr = self.braco.indice_para_numero_usuario(idx)
                log.debug(
                    f"🖱️ Scroll motor | J{num_usr} ({junta.nome}) | "
                    f"delta={sinal * 3}° | "
                    f"angulo={math.degrees(junta.angulo):.1f}°"
                )

    def _processar_mouse_motion(self, evento) -> None:
        """
        Processa movimento do mouse.

        Se arrastando junta: calcula delta de ângulo usando a projeção
        do eixo de rotação na tela (ver renderizador.calcular_delta_angulo).

        Se arrastando câmera: ajusta azimute/elevação proporcionalmente
        ao movimento horizontal/vertical.
        """
        self.pos_mouse = evento.pos
        dx = evento.pos[0] - self.pos_mouse_anterior[0]
        dy = evento.pos[1] - self.pos_mouse_anterior[1]

        # ── Arrastar junta ───────────────────────────────────────────
        if self.arrastando_junta and self.junta_selecionada >= 0:
            if evento.pos[0] < PAINEL_X:
                delta = self.renderizador.calcular_delta_angulo(
                    self.braco, self._resultado,
                    self.junta_selecionada, (dx, dy),
                )
                junta = self.braco.juntas[self.junta_selecionada]
                self.braco.definir_angulo(
                    self.junta_selecionada, junta.angulo + delta
                )
                self._atualizar_cinematica()

        # ── Pan de câmera (botão do meio ou Shift+direito) ───────
        elif self.pan_camera:
            self.renderizador.camera.pan(dx, dy)

        # ── Rotação de câmera (botão direito) ──────────────────
        elif self.arrastando_camera:
            cam = self.renderizador.camera
            cam.azimute += dx * 0.005
            cam.elevacao = max(
                math.radians(-89),
                min(math.radians(89), cam.elevacao + dy * 0.005),
            )

        self.pos_mouse_anterior = evento.pos

    def _processar_mouse_up(self, evento) -> None:
        """Processa liberar botão do mouse."""
        if evento.button == 1:
            if self.arrastando_junta:
                log.info(
                    f"🖱️ Junta liberada | idx={self.junta_selecionada} | "
                    f"pos=({evento.pos[0]}, {evento.pos[1]})"
                )
            self.arrastando_junta = False
        elif evento.button == 2:
            self.pan_camera = False
            log.debug("🖱️ Pan de câmera finalizado")
        elif evento.button == 3:
            self.arrastando_camera = False
            self.pan_camera = False
            log.debug("🖱️ Câmera liberada")

    def _mover_para_destino(self) -> None:
        """
        Calcula IK para o destino informado e inicia animação suave.

        Utiliza Cyclic Coordinate Descent (CCD) para encontrar os
        ângulos alvo, depois interpola suavemente da pose atual até
        a pose alvo usando ease-in-out cosseno.
        """
        alvo = np.array([
            self.renderizador.campo_x.obter_valor(),
            self.renderizador.campo_y.obter_valor(),
            self.renderizador.campo_z.obter_valor(),
        ])

        log.info(
            f"🎯 Mover para destino | "
            f"alvo=({alvo[0]:.1f}, {alvo[1]:.1f}, {alvo[2]:.1f})"
        )

        angulos_alvo, erro = self.braco.cinematica_inversa_ccd(alvo)

        if erro > 20.0:
            self.renderizador.definir_status_ik(f"Erro:{erro:.0f}", sucesso=False)
            log.warning(
                f"⚠️ Destino difícil de alcançar | erro={erro:.1f} | "
                f"alvo=({alvo[0]:.1f}, {alvo[1]:.1f}, {alvo[2]:.1f})"
            )
        else:
            self.renderizador.definir_status_ik(f"OK e:{erro:.1f}", sucesso=True)

        # Inicia animação suave
        self.angulos_inicio = self.braco.obter_angulos()
        self.angulos_alvo = angulos_alvo
        self.frame_animacao = 0
        self.animando = True

        log.info(
            f"🎬 Animação iniciada | "
            f"frames={self.total_frames_animacao} | "
            f"erro_ik={erro:.2f}"
        )

    def _iniciar_gravacao(self) -> None:
        if not self.gravador.gravando:
            arquivo = self.gravador.iniciar_gravacao()
            self.renderizador.btn_gravar.ativo = False
            self.renderizador.btn_parar.ativo = True
            log.info(f"📹 Gravação iniciada | arquivo={arquivo}")

    def _parar_gravacao(self) -> None:
        if self.gravador.gravando:
            arquivo = self.gravador.parar_gravacao()
            self.renderizador.btn_gravar.ativo = True
            self.renderizador.btn_parar.ativo = False
            log.info(f"⏹️ Gravação parada | arquivo={arquivo}")

    def _atualizar_cinematica(self) -> None:
        """Recalcula a cinemática direta e atualiza o cache."""
        self._resultado = self.braco.cinematica_direta()

    def atualizar(self) -> None:
        """
        Atualiza o estado da aplicação a cada frame.

        - Animação suave (se ativa): interpola ângulos com ease-in-out.
        - Recalcula cinemática direta.
        - Detecta hover sobre juntas.
        - Grava frame se gravação ativa.
        """
        # ── Animação suave até destino ───────────────────────────
        if self.animando:
            self.frame_animacao += 1
            t = self.frame_animacao / self.total_frames_animacao
            if t >= 1.0:
                t = 1.0
                self.animando = False
                log.info("🎬 Animação concluída")
            # Ease-in-out com cosseno: suaviza início e fim
            t_smooth = (1.0 - math.cos(t * math.pi)) / 2.0
            for i in range(len(self.braco.juntas)):
                angulo = (
                    self.angulos_inicio[i]
                    + (self.angulos_alvo[i] - self.angulos_inicio[i]) * t_smooth
                )
                self.braco.juntas[i].angulo = angulo

        self._atualizar_cinematica()

        # Hover sobre juntas (apenas se não arrastando)
        if not self.arrastando_junta and self.pos_mouse[0] < PAINEL_X:
            hover = self.renderizador.encontrar_junta_proxima(
                self.braco, self._resultado, self.pos_mouse, raio=25.0
            )
            if hover >= 0:
                self.junta_selecionada = hover
        elif not self.arrastando_junta:
            # Mantém seleção por teclado se existir
            pass

        # Gravação
        if self.gravador.gravando:
            ef = self._resultado.posicoes[-1]
            self.gravador.gravar_frame(
                angulos_graus=self.braco.obter_angulos_graus(),
                pos_efetuador=(ef[0], ef[1], ef[2]),
            )

    def renderizar(self) -> None:
        """Renderiza o frame atual."""
        self.renderizador.renderizar(
            self.tela, self.braco,
            resultado=self._resultado,
            gravando=self.gravador.gravando,
            frames_gravados=self.gravador.frames_gravados,
            junta_sel=self.junta_selecionada,
            pos_mouse=self.pos_mouse,
        )
        pygame.display.flip()

    def executar(self) -> None:
        """
        Loop principal da aplicação.

        Estrutura:
          while rodando:
              1. processar_eventos()  → Entrada
              2. atualizar()          → Lógica
              3. renderizar()         → Desenho
              4. clock.tick(FPS)      → Controle de FPS
        """
        log.info(f"🎮 Game loop iniciado | fps_alvo={FPS}")

        while self.rodando:
            self.processar_eventos()
            self.atualizar()
            self.renderizar()
            self.relogio.tick(FPS)

        if self.gravador.gravando:
            self.gravador.parar_gravacao()

        pygame.quit()
        log.info("👋 Aplicação encerrada com sucesso")


def main():
    """Ponto de entrada da aplicação."""
    log.info("main() chamada | iniciando aplicação 3D")
    app = AplicacaoBracoRobotico()
    app.executar()


if __name__ == "__main__":
    main()
