"""
Detector de emoções e atributos faciais.

Detecção de rosto: YuNet (ONNX, preciso) com fallback para Haar cascade (embutido no OpenCV).
Emoções: HSEmotion EfficientNet-B0 treinado no AffectNet.

Compatível com Python 3.14+ e qualquer versão do MediaPipe (não usa mp.solutions).

Setup (dentro do virtualenv):
    pip install hsemotion timm==0.9.16

Download do modelo YuNet (execute UMA vez na raiz do projeto):
    python -c "
    import urllib.request
    urllib.request.urlretrieve(
        'https://github.com/opencv/opencv_zoo/releases/download/v1.0.0/face_detection_yunet_2023mar.onnx',
        'dados/face_detection_yunet_2023mar.onnx'
    )"
"""

import cv2
import numpy as np
import time
import os
from pathlib import Path

# ── Monkey-patch torch.load (PyTorch 2.6+ mudou default de weights_only) ──────
try:
    import torch
    _torch_load_orig = torch.load
    def _torch_load_compat(*a, **kw):
        kw.setdefault("weights_only", False)
        return _torch_load_orig(*a, **kw)
    torch.load = _torch_load_compat
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

# ── HSEmotion ─────────────────────────────────────────────────────────────────
HSEMOTION_OK = False
_fer = None
try:
    from hsemotion.facial_emotions import HSEmotionRecognizer
    _fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew", device="cpu")
    HSEMOTION_OK = True
    print("✅ HSEmotion carregado.")
except Exception as e:
    print(f"[AVISO] HSEmotion indisponível: {e}")
    print("   → pip install hsemotion  (dentro do virtualenv)")

# ── Mapeamento de emoções ─────────────────────────────────────────────────────
# HSEmotion enet_b0_8_best_afew usa 8 classes
EMOCAO_PT = {
    "Anger":    "Raiva",
    "Contempt": "Desprezo",
    "Disgust":  "Nojo",
    "Fear":     "Medo",
    "Happiness":"Feliz",
    "Neutral":  "Neutro",
    "Sadness":  "Triste",
    "Surprise": "Surpresa",
}

COR_EMOCAO = {
    "Happiness": (0,   220, 120),
    "Sadness":   (200, 100,  50),
    "Anger":     (0,     0, 220),
    "Fear":      (150,   0, 200),
    "Surprise":  (0,   200, 255),
    "Disgust":   (0,   160,  80),
    "Contempt":  (200, 160,   0),
    "Neutral":   (180, 180, 180),
}

# ── Paths de modelo ───────────────────────────────────────────────────────────
_BASE = Path(__file__).resolve().parent
_YUNET_PATHS = [
    _BASE / "dados" / "face_detection_yunet_2023mar.onnx",
    _BASE / ".." / "dados" / "face_detection_yunet_2023mar.onnx",
    Path("dados/face_detection_yunet_2023mar.onnx").resolve(),
]


class DetectorEmocoes:
    def __init__(self):
        self._detector  = None   # YuNet ou Haar
        self._usar_haar = False
        self._inicializar_detector()

        # Throttle de emoção: 0.4 s por posição de rosto
        self._intervalo = 0.4
        self._ultimo    = 0.0
        self._cache: dict[str, str] = {}

    # ── Inicialização do detector de rosto ────────────────────────────────────

    def _inicializar_detector(self):
        # Tenta YuNet primeiro (mais preciso)
        yunet_path = None
        for p in _YUNET_PATHS:
            if p.exists():
                yunet_path = str(p)
                break

        if yunet_path:
            try:
                self._detector = cv2.FaceDetectorYN.create(
                    model=yunet_path,
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.6,
                    nms_threshold=0.3,
                    top_k=5,
                )
                print(f"✅ YuNet carregado de: {yunet_path}")
                return
            except Exception as e:
                print(f"[AVISO] YuNet falhou: {e}")

        # Fallback: Haar cascade (embutido no OpenCV, sem downloads)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector  = cv2.CascadeClassifier(cascade_path)
        self._usar_haar = True
        if self._detector.empty():
            print("[AVISO] Haar cascade não carregou — sem detecção de rosto")
            self._detector = None
        else:
            print("✅ Haar cascade carregado (fallback).")
            print("   [INFO] Para melhor precisão, baixe o modelo YuNet:")
            print("   python setup_modelos.py")

    # ── Detecção de rostos ────────────────────────────────────────────────────

    def _detectar_rostos(self, frame_bgr):
        """Retorna lista de (x, y, w, h) dos rostos detectados."""
        if self._detector is None:
            return []

        h, w = frame_bgr.shape[:2]

        if not self._usar_haar:
            # YuNet
            self._detector.setInputSize((w, h))
            _, faces = self._detector.detect(frame_bgr)
            if faces is None:
                return []
            resultado = []
            for face in faces:
                fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                # Garante que está dentro da imagem
                fx = max(0, fx)
                fy = max(0, fy)
                fw = min(fw, w - fx)
                fh = min(fh, h - fy)
                resultado.append((fx, fy, fw, fh))
            return resultado
        else:
            # Haar cascade
            gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray  = cv2.equalizeHist(gray)  # melhora contraste para Haar
            faces = self._detector.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(60, 60),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) == 0:
                return []
            return [(int(x), int(y), int(w_), int(h_)) for x, y, w_, h_ in faces]

    # ── Análise de emoção ─────────────────────────────────────────────────────

    def _analisar_emocao(self, frame_bgr, x, y, w, h) -> str | None:
        if not HSEMOTION_OK:
            return None
        agora = time.time()
        chave = f"{x//20},{y//20}"
        if agora - self._ultimo < self._intervalo:
            return self._cache.get(chave)
        self._ultimo = agora
        try:
            rosto = frame_bgr[y:y+h, x:x+w]
            if rosto.size == 0:
                return None
            rosto_rgb = cv2.cvtColor(rosto, cv2.COLOR_BGR2RGB)
            emocao, _ = _fer.predict_emotions(rosto_rgb, logits=False)
            self._cache[chave] = emocao
            return emocao
        except Exception:
            return None

    # ── Detecção de óculos ────────────────────────────────────────────────────

    def _tem_oculos(self, frame_gray, x, y, w, h) -> bool:
        try:
            rosto = frame_gray[y:y+h, x:x+w]
            if rosto.size == 0:
                return False
            h_r    = rosto.shape[0]
            regiao = rosto[int(h_r*0.15):int(h_r*0.50), :]
            edges  = cv2.Canny(regiao, 50, 150)
            linhas = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=25,
                                     minLineLength=w//6, maxLineGap=10)
            return linhas is not None and len(linhas) >= 2
        except Exception:
            return False

    # ── Desenho de labels ─────────────────────────────────────────────────────

    def _draw_labels(self, frame, linhas, x, y, y2, cor):
        fonte = cv2.FONT_HERSHEY_DUPLEX
        for i, txt in enumerate(linhas):
            yy = y - 8 - i * 22
            if yy < 14:
                yy = y2 + 22 + i * 22
            (tw, th), _ = cv2.getTextSize(txt, fonte, 0.55, 1)
            cv2.rectangle(frame, (x, yy-th-4), (x+tw+6, yy+2), cor, -1)
            cv2.putText(frame, txt, (x+3, yy-2), fonte, 0.55, (0, 0, 0), 1)

    # ── API pública ───────────────────────────────────────────────────────────

    def processar(self, frame_bgr) -> int:
        h_frame, _ = frame_bgr.shape[:2]
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rostos     = self._detectar_rostos(frame_bgr)

        for (x, y, w, h) in rostos:
            emocao = self._analisar_emocao(frame_bgr, x, y, w, h)
            cor    = COR_EMOCAO.get(emocao, (200, 200, 200)) if emocao else (200, 200, 200)

            cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), cor, 2)

            linhas = []
            if emocao:
                linhas.append(EMOCAO_PT.get(emocao, emocao))
            if self._tem_oculos(frame_gray, x, y, w, h):
                linhas.append("Oculos")

            self._draw_labels(frame_bgr, linhas, x, y, y+h, cor)

        return len(rostos)