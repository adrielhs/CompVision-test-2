# 👁️ Detector de Visão Computacional — Formar

Sistema de visão computacional em tempo real com detecção de objetos,
emoções faciais, gestos de mão e reconhecimento do logotipo Formar.

---

## Capacidades

| Módulo | O que detecta |
|---|---|
| **YOLO11n** | 80 classes COCO: pessoas, veículos, animais, eletrônicos, móveis, alimentos, sinais... |
| **MediaPipe Hands** | Esqueleto das mãos + 8 gestos (fechada, aberta, paz, apontando, rock, joinha...) |
| **MediaPipe FaceMesh** | Landmarks faciais, direção do olhar, presença de óculos |
| **DeepFace** | 7 emoções: feliz, triste, raiva, medo, surpresa, nojo, neutro |
| **ORB + FLANN** | Logotipo Formar em qualquer escala, ângulo e iluminação |
| **Descritor de cena** | Texto descritivo do ambiente gerado automaticamente |

---

## Instalação

```bash
# 1. Crie e ative o ambiente virtual
python -m venv vision-env
source vision-env/bin/activate

# 2. Instale as dependências
pip install -r requirements.txt

# 3. (Opcional) Gere dataset aumentado do logo para melhor robustez
python utils/gerar_dataset_logo.py
```

### Raspberry Pi — dependências extras
```bash
sudo apt update
sudo apt install -y libatlas-base-dev libhdf5-dev python3-dev
sudo apt install -y libgstreamer1.0-dev libavcodec-dev libavformat-dev libswscale-dev
pip install --extra-index-url https://www.piwheels.org/simple mediapipe
```

---

## Uso

```bash
# Câmera padrão (id=0)
python detector.py

# Câmera específica
python detector.py 1
```

### Controles
| Tecla | Ação |
|---|---|
| `Q` | Encerrar |

---

## Estrutura do projeto

```
detector_formar/
├── detector.py                  # Script principal
├── requirements.txt
├── hand_landmarker.task         # Baixado automaticamente na 1ª execução
├── utils/
│   ├── detector_logo.py         # ORB + FLANN para logo Formar
│   ├── detector_emocoes.py      # FaceMesh + DeepFace
│   ├── descricao_cena.py        # Descritor textual da cena
│   └── gerar_dataset_logo.py    # Augmentação do logo para treino
└── dados/
    └── formar_logo/
        ├── logo_original.png    # Logo base
        └── augmented/           # Gerado por gerar_dataset_logo.py
```

---

## Performance esperada

| Hardware | FPS aproximado |
|---|---|
| Notebook Intel/AMD (sem GPU) | 12–20 FPS |
| Raspberry Pi 4 (4 GB) | 4–8 FPS |
| Notebook com NVIDIA GPU | 25–40 FPS |

> Para Raspberry Pi, o DeepFace é desativado automaticamente se não instalado,
> mantendo a performance acima de 5 FPS.

---

## Reconhecimento do logotipo Formar

O detector usa **ORB (Oriented FAST and Rotated BRIEF)** + **FLANN matcher** +
**Homografia RANSAC**, que funciona bem em:
- Diferentes escalas (30% a 200% do tamanho original)
- Rotações de até ±45°
- Variações de iluminação
- Perspectiva levemente distorcida

Para aumentar a robustez, execute `gerar_dataset_logo.py` e use as imagens
geradas para validar visualmente as detecções.
