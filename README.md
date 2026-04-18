![visitors](https://visitor-badge.laobi.icu/badge?page_id=carlosdelfino.braco-robotico-7dof)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC_BY--SA_4.0-blue.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
![Language: Portuguese](https://img.shields.io/badge/Language-Portuguese-brightgreen.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Prática-green)
![Status](https://img.shields.io/badge/Status-Educa%C3%A7%C3%A3o-brightgreen)
![Repository Size](https://img.shields.io/github/repo-size/carlosdelfino/braco-robotico-7dof)
![Last Commit](https://img.shields.io/github/last-commit/carlosdelfino/braco-robotico-7dof)

# 🤖 Simulador de Braço Robótico 3D — 7 Graus de Liberdade (7-DOF)

Aplicação didática interativa para estudo de algoritmos de manipulação de braços robóticos. Simula um braço **tridimensional** com 7 juntas rotacionais em eixos X, Y e Z, permitindo interação direta via mouse, câmera orbital e gravação de movimentos em CSV.

## 🎯 Disposição dos Motores e Eixos

Numeração: **J1 = ponta (efetuador)**, **J7 = base**.

| Junta | Eixo | Função | Movimento |
|-------|------|--------|-----------|
| **J1** | **X** (Roll) | Efetuador | **Gira a ponta sobre o próprio eixo** |
| **J2** | **Y** (Yaw) | Pulso lateral | Desvio lateral do pulso |
| **J3** | **Z** (Pitch) | Pulso | Flexão do pulso |
| **J4** | **X** (Roll) | Antebraço | Torção/roll do antebraço |
| **J5** | **Z** (Pitch) | Cotovelo | Flexão do cotovelo |
| **J6** | **Z** (Pitch) | Ombro | Levanta/abaixa o braço |
| **J7** | **Y** (Yaw) | Base | Gira todo o braço horizontalmente |

Com essa configuração:

- **Movimentos em X:** J7(Y) + J2(Y) posicionam lateralmente
- **Movimentos em Y:** J6(Z) + J5(Z) + J3(Z) controlam altura/alcance
- **Movimentos em Z:** J7(Y) fornece profundidade; J4(X) e J1(X) fornecem roll

## 📐 Conceitos Fundamentais

### Cinemática Direta 3D (Forward Kinematics)

Utiliza encadeamento de **matrizes de rotação 3×3** para calcular posições no espaço tridimensional:

```
Para cada junta i:
  1. direção_ref = orientação_atual × [0, 1, 0]   (referência se θ=0)
  2. R_i = Matriz de rotação(eixo_i, θ_i)
  3. orientação = orientação × R_i                  (acumula rotação)
  4. vetor_elo = orientação × [0, L_i, 0]            (elo no mundo)
  5. posição_i = posição_{i-1} + vetor_elo
```

### Matrizes de Rotação 3D

```
Rx(θ) = [[1,    0,     0  ],     Roll  (eixo X)
          [0,  cosθ, -sinθ],
          [0,  sinθ,  cosθ]]

Ry(θ) = [[ cosθ, 0, sinθ],     Yaw   (eixo Y)
          [  0,   1,   0  ],
          [-sinθ, 0, cosθ]]

Rz(θ) = [[cosθ, -sinθ, 0],     Pitch (eixo Z)
          [sinθ,  cosθ, 0],
          [  0,     0,   1]]
```

### Interação 3D com Mouse

Quando o usuário arrasta uma junta, o sistema projeta o eixo de rotação na tela e calcula o delta angular baseado no movimento perpendicular ao eixo projetado:

```
1. Projeta o eixo de rotação 3D → direção 2D na tela
2. Calcula a perpendicular ao eixo projetado
3. Projeta o delta do mouse nessa perpendicular
4. Δθ = projeção × sensibilidade
```

### Modelo do Braço

```
Base ─[J7:Y]─ elo(80) ─[J6:Z]─ elo(70) ─[J5:Z]─ elo(65) ─[J4:X]─
     elo(55) ─[J3:Z]─ elo(45) ─[J2:Y]─ elo(40) ─[J1:X]─ elo(25) ─ Ponta
```

Cada junta possui:
- **Nome** identificador
- **Eixo** de rotação (X, Y ou Z)
- **Ângulo** de rotação (±180°)
- **Comprimento** do elo seguinte
- **Cor** distinta para visualização

## 🚀 Instalação e Execução

### 1. Criar ambiente virtual

```bash
cd "Braço Robótico"
python3 -m venv venv
```

### 2. Instalar dependências

```bash
./venv/bin/pip install -r requirements.txt
```

### 3. Executar

```bash
./venv/bin/python main.py
```

## 🎮 Controles

### Mouse
| Botão | Ação |
|-------|------|
| **Esquerdo** (arrastar) | Seleciona e move uma junta |
| **Direito** (arrastar) | Gira a câmera orbital |
| **Scroll** | Zoom (aproximar/afastar) |

### Teclado
| Tecla | Ação |
|-------|------|
| `1`-`7` | Selecionar junta específica |
| `←` `→` | Ajustar ângulo da junta (±2°) |
| `↑` `↓` | Ajustar ângulo da junta (±10°) |
| `R` | Resetar braço para pose inicial |
| `G` | Iniciar gravação de movimentos |
| `S` | Parar gravação |
| `ESC` | Sair da aplicação |

### Botões
- **GRAVAR** — Inicia gravação em CSV
- **PARAR** — Para gravação e salva o arquivo
- **RESETAR** — Volta à pose inicial

## 📂 Estrutura do Projeto

```
Braço Robótico/
├── main.py                 # Ponto de entrada
├── requirements.txt        # Dependências (pygame, numpy)
├── README.md               # Este arquivo
├── src/
│   ├── __init__.py
│   ├── aplicacao.py        # Loop principal, interação 3D e integração
│   ├── cinematica.py       # Cinemática 3D com matrizes de rotação
│   ├── gravador_csv.py     # Gravação de movimentos em CSV (3D)
│   ├── logger_config.py    # Configuração de logging com emoticons
│   └── renderizador.py     # Renderização 3D com câmera orbital
├── logs/                   # Logs da aplicação (auto-gerado)
├── gravacoes/              # Arquivos CSV de movimentos
└── venv/                   # Ambiente virtual Python
```

## 📊 Formato do CSV de Gravação

```csv
timestamp_s,j1_graus,j2_graus,j3_graus,j4_graus,j5_graus,j6_graus,j7_graus,efetuador_x,efetuador_y,efetuador_z
0.000,0.00,-60.00,-45.00,0.00,-30.00,0.00,0.00,254.3,6.2,0.0
0.016,5.00,-60.00,-45.00,0.00,-30.00,0.00,0.00,251.8,6.2,22.1
```

## 🎨 Elementos Visuais

| Elemento | Descrição |
|----------|----------|
| **Linhas coloridas** | Elos do braço (cada cor = uma junta) |
| **Círculos** | Pontos de articulação (juntas) |
| **Linhas pontilhadas coloridas** | Eixo de referência 0° de cada junta |
| **Linhas pontilhadas nos eixos** | Eixo de rotação (X=verm, Y=verde, Z=azul) |
| **Arcos coloridos** | Ângulo de rotação atual (3D, via Rodrigues) |
| **Rótulos** | Eixo e ângulo em graus (ex: `Z:+45°`) |
| **Cruz amarela** | Posição do efetuador final |
| **Anel amarelo** | Junta selecionada/sob o mouse |
| **Grade no chão** | Plano Y=0 para referência 3D |
| **Eixos XYZ** | Indicador de orientação na origem |

## 📷 Câmera Orbital

A câmera usa projeção ortográfica e orbita ao redor do braço:
- **Azimute** (horizontal): rotação em torno de Y
- **Elevação** (vertical): inclinação da vista
- **Zoom**: escala da projeção

## 📚 Referências Didáticas

- **Cinemática Direta 3D:** Encadeamento de matrizes de rotação para calcular posições no espaço
- **Matrizes Rx, Ry, Rz:** Rotações fundamentais em torno dos eixos coordenados
- **Fórmula de Rodrigues:** Rotação de vetor em torno de eixo arbitrário
- **Projeção Ortográfica:** Mapeamento 3D→2D sem distorção de perspectiva
- **Graus de Liberdade (DOF):** Número de parâmetros independentes que definem a configuração

---
**Resumo:** Este arquivo contém a documentação principal do Simulador 3D de Braço Robótico 7-DOF com eixos X/Y/Z, câmera orbital e gravação CSV.
**Data de Criação:** 2025-10-15
