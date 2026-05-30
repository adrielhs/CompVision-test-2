"""
👁️ Detector de Visão Computacional — Expandido
Detecta: pessoas, objetos, veículos, animais, eletrônicos, móveis
         emoções faciais, atributos visuais, logotipo Formar
Otimizado para Raspberry Pi 4 e notebooks (x86/ARM)
"""

import cv2
import numpy as np
import time
import sys
import os
import threading
import urllib.request
import pygame

# ── Garante que os módulos locais são encontrados ─────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))

from detector_logo    import DetectorLogo
from detector_emocoes import DetectorEmocoes
from descricao_cena   import DescricaoCena

# ─── Imports opcionais ────────────────────────────────────────────────────────

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("[AVISO] ultralytics não instalada. Rode: pip install ultralytics")

try:
    import mediapipe as mp
    from mediapipe import Image as MpImage, ImageFormat as MpImageFormat
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python.vision import (
        HandLandmarker, HandLandmarkerOptions, RunningMode,
    )
    MP_OK = True
except ImportError:
    MP_OK = False
    print("[AVISO] mediapipe não instalada. Rode: pip install mediapipe")


# ─── Modelo MediaPipe Hands ───────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

def baixar_modelo_mediapipe():
    if os.path.exists(MODEL_PATH):
        return True
    print("📥 Baixando modelo MediaPipe Hands (~30 MB)…")
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=60) as r, open(MODEL_PATH, "wb") as f:
            total    = int(r.headers.get("Content-Length", 0))
            baixado  = 0
            while True:
                chunk = r.read(65536)
                if not chunk: break
                f.write(chunk)
                baixado += len(chunk)
                if total:
                    print(f"\r   {baixado/total*100:5.1f}%", end="", flush=True)
        print(f"\n✅ Modelo salvo.")
        return True
    except Exception as e:
        print(f"\n❌ Falha: {e}")
        return False


# ─── Constantes visuais ───────────────────────────────────────────────────────

COR_PESSOA   = (0, 220, 120)
COR_ANIMAL   = (0, 180, 255)
COR_OBJETO   = (255, 200, 0)
COR_VEICULO  = (80, 80, 255)
COR_ELETRON  = (255, 120, 0)
COR_MOVEL    = (180, 255, 180)
COR_MAO      = (255, 80, 200)
FONTE        = cv2.FONT_HERSHEY_DUPLEX

CLASSES_PESSOA   = {0}
CLASSES_ANIMAL   = {14,15,16,17,18,19,20,21,22,23}
CLASSES_VEICULO  = {1,2,3,4,5,6,7,8}
CLASSES_ELETRON  = {63,64,65,66,67,72,73,74,75,76}   # laptop,mouse,remote,keyboard,phone,tv…
CLASSES_MOVEL    = {56,57,58,59,60,61}                # chair,couch,bed,table,toilet…

DEDOS_TIP = [4, 8, 12, 16, 20]
DEDOS_PIP = [3, 6, 10, 14, 18]

CONEXOES_MAO = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


# ─── Gestos ───────────────────────────────────────────────────────────────────

def interpretar_gesto(dedos):
    pol, ind, med, ane, min_ = dedos
    abertos = sum(dedos)
    if abertos == 0:                                         return "✊ Fechada"
    if abertos == 5:                                         return "🖐 Aberta"
    if ind and not med and not ane and not min_:             return "☝ Apontando"
    if ind and med and not ane and not min_:                 return "✌ Paz"
    if ind and med and ane and not min_:                     return "3 dedos"
    if pol and not ind and not med and not ane and min_:     return "🤙 Chamada"
    if not pol and ind and not med and not ane and min_:     return "🤘 Rock!"
    if pol and not ind and not med and not ane and not min_: return "👍 Joinha"
    return f"{abertos} dedos"


# ─── Desenho ──────────────────────────────────────────────────────────────────

def escolher_cor(cid):
    if cid in CLASSES_PESSOA:  return COR_PESSOA
    if cid in CLASSES_ANIMAL:  return COR_ANIMAL
    if cid in CLASSES_VEICULO: return COR_VEICULO
    if cid in CLASSES_ELETRON: return COR_ELETRON
    if cid in CLASSES_MOVEL:   return COR_MOVEL
    return COR_OBJETO

def desenhar_caixa(frame, x1, y1, x2, y2, label, cor, conf):
    r = 16
    for (px, py, dx, dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*r,py),cor,3)
        cv2.line(frame,(px,py),(px,py+dy*r),cor,3)
    texto = f"{label} {conf:.0%}"
    (tw,th),_ = cv2.getTextSize(texto, FONTE, 0.52, 1)
    cv2.rectangle(frame,(x1,y1-th-8),(x1+tw+8,y1),cor,-1)
    cv2.putText(frame,texto,(x1+4,y1-4),FONTE,0.52,(0,0,0),1)

def desenhar_esqueleto_mao(frame, lms, w, h):
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in lms]
    for (a,b) in CONEXOES_MAO:
        cv2.line(frame, pts[a], pts[b], COR_MAO, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255,255,255), -1)
        cv2.circle(frame, pt, 4, COR_MAO, 1)

def desenhar_hud(frame, fps, n_pessoas, n_rostos, n_objetos, gesto, descricao, logo_detectado):
    h, w = frame.shape[:2]
    ov = frame.copy()
    # Barra superior
    cv2.rectangle(ov,(0,0),(w,56),(10,10,10),-1)
    # Barra inferior para descrição
    cv2.rectangle(ov,(0,h-36),(w,h),(10,10,10),-1)
    frame[:] = cv2.addWeighted(ov,0.72,frame,0.28,0)

    # Linha superior
    info = (f"FPS:{fps:4.1f}  Pessoas:{n_pessoas}  Rostos:{n_rostos}  "
            f"Objetos:{n_objetos}  Gesto: {gesto or '---'}")
    if logo_detectado:
        info += "  | 🔵 Formar ✓"
    cv2.putText(frame, info,   (10,22),  FONTE, 0.52, (220,220,220), 1)
    cv2.putText(frame, "Q=sair",(w-80,22),FONTE, 0.45,(120,120,120), 1)

    # Linha inferior — descrição da cena
    cv2.putText(frame, descricao, (10, h-10), FONTE, 0.48, (180,220,255), 1)


# ─── Janela Pygame ────────────────────────────────────────────────────────────

class JanelaPygame:
    def __init__(self, titulo, w, h):
        pygame.init()
        self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption(titulo)

    def mostrar(self, frame_bgr):
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        self.screen.blit(surf, (0, 0))
        pygame.display.flip()

    def checar_saida(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                return True
        return False

    def fechar(self):
        pygame.quit()


# ─── Thread da câmera ─────────────────────────────────────────────────────────

class CameraThread(threading.Thread):
    def __init__(self, camera_id=0):
        super().__init__(daemon=True)
        print(f"📷 Abrindo câmera {camera_id}…")
        self.cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Câmera {camera_id} não encontrada.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.ret   = False
        self.lock  = threading.Lock()
        self._stop = False

    def run(self):
        while not self._stop:
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                with self.lock:
                    self.ret   = ret
                    self.frame = frame.copy()

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.ret, self.frame.copy()

    def stop(self):
        self._stop = True
        time.sleep(0.1)
        self.cap.release()


# ─── Detector principal ───────────────────────────────────────────────────────

class Detector:
    def __init__(self, camera_id=0, confianca=0.45):
        self.confianca = confianca

        # YOLO
        if YOLO_OK:
            print("📦 Carregando YOLO11n…")
            self.yolo = YOLO("yolo11n.pt")
            self.yolo.predict(np.zeros((480,640,3),dtype=np.uint8),
                              verbose=False, device="cpu", imgsz=320)
            print("✅ YOLO carregado.")
        else:
            self.yolo = None

        # MediaPipe Hands
        self.landmarker = None
        if MP_OK and baixar_modelo_mediapipe():
            print("🖐  Carregando MediaPipe Hands…")
            opts = HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = HandLandmarker.create_from_options(opts)
            print("✅ MediaPipe Hands carregado.")

        # Emoções + face mesh
        print("😊 Carregando detector de emoções…")
        self.emocoes = DetectorEmocoes()

        # Logo Formar
        print("🔵 Carregando detector do logo Formar…")
        try:
            self.logo_det = DetectorLogo()
        except Exception as e:
            print(f"[AVISO] Logo Formar não carregado: {e}")
            self.logo_det = None

        # Descrição de cena
        self.cena = DescricaoCena()

        # Câmera
        self.cam = CameraThread(camera_id)
        self.cam.start()

        self._fps_t = time.time()
        self._fps_n = 0
        self._fps   = 0.0

        # Throttle do logo (pesado — roda a cada 5 frames)
        self._frame_count  = 0
        self._logo_cache   = (False, None, 0.0)

        print("✅ Pronto! Pressione Q para sair.\n")

    def _tick_fps(self):
        self._fps_n += 1
        now = time.time()
        if now - self._fps_t >= 1.0:
            self._fps   = self._fps_n / (now - self._fps_t)
            self._fps_n = 0
            self._fps_t = now
        return self._fps

    def _dedos_abertos(self, lms):
        abertos = [lms[DEDOS_TIP[0]].x < lms[DEDOS_PIP[0]].x]
        for tip, pip in zip(DEDOS_TIP[1:], DEDOS_PIP[1:]):
            abertos.append(lms[tip].y < lms[pip].y)
        return abertos

    def rodar(self):
        ultimo_gesto = ""

        print("Aguardando primeiro frame…")
        while True:
            r = self.cam.get_frame()
            if r is not None: break
            time.sleep(0.05)

        _, frame_ini = self.cam.get_frame()
        h0, w0 = frame_ini.shape[:2]
        janela = JanelaPygame("Visao Computacional — Q para sair", w0, h0)
        print("Câmera OK, iniciando detecção.")

        while True:
            resultado = self.cam.get_frame()
            if resultado is None: continue
            ret, frame = resultado
            if not ret or frame is None or frame.size == 0: continue

            self._frame_count += 1
            fps       = self._tick_fps()
            n_pessoas = 0
            n_objetos = 0
            objetos_frame = []

            # ── YOLO ────────────────────────────────────────────────────────
            if self.yolo is not None:
                try:
                    res_yolo = self.yolo.predict(
                        frame, conf=self.confianca,
                        verbose=False, device="cpu", imgsz=320,
                    )
                    for r in res_yolo:
                        for box in r.boxes:
                            cid  = int(box.cls[0])
                            conf = float(box.conf[0])
                            nome = r.names[cid]
                            x1,y1,x2,y2 = map(int, box.xyxy[0])
                            cor = escolher_cor(cid)
                            if cid in CLASSES_PESSOA:
                                n_pessoas += 1
                            else:
                                n_objetos += 1
                            objetos_frame.append(nome)
                            desenhar_caixa(frame, x1, y1, x2, y2, nome, cor, conf)
                except Exception as e:
                    print(f"[YOLO erro] {e}")

            self.cena.atualizar(objetos_frame)
            descricao = self.cena.gerar_descricao()

            # ── Emoções / Face Mesh ──────────────────────────────────────────
            try:
                n_rostos = self.emocoes.processar(frame)
            except Exception as e:
                n_rostos = 0
                print(f"[Emoções erro] {e}")

            # ── MediaPipe Hands ──────────────────────────────────────────────
            if self.landmarker is not None:
                try:
                    h_f, w_f = frame.shape[:2]
                    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts_ms = int(time.time() * 1000)
                    mp_img = MpImage(image_format=MpImageFormat.SRGB, data=rgb)
                    res_mp = self.landmarker.detect_for_video(mp_img, ts_ms)
                    if res_mp.hand_landmarks:
                        for hand_lms in res_mp.hand_landmarks:
                            desenhar_esqueleto_mao(frame, hand_lms, w_f, h_f)
                            xs = [lm.x*w_f for lm in hand_lms]
                            ys = [lm.y*h_f for lm in hand_lms]
                            mx1,my1 = int(min(xs))-12, int(min(ys))-12
                            mx2,my2 = int(max(xs))+12, int(max(ys))+12
                            cv2.rectangle(frame,(mx1,my1),(mx2,my2),COR_MAO,2)
                            dedos = self._dedos_abertos(hand_lms)
                            ultimo_gesto = interpretar_gesto(dedos)
                            cv2.putText(frame, ultimo_gesto,(mx1,my2+24),
                                        FONTE,0.7,COR_MAO,2)
                    else:
                        ultimo_gesto = ""
                except Exception as e:
                    print(f"[Hands erro] {e}")

            # ── Logo Formar (throttle: a cada 5 frames) ──────────────────────
            if self.logo_det is not None:
                if self._frame_count % 5 == 0:
                    try:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        encontrado, corners, conf_logo = self.logo_det.detectar(gray)
                        self._logo_cache = (encontrado, corners, conf_logo)
                    except Exception as e:
                        print(f"[Logo erro] {e}")

                encontrado, corners, conf_logo = self._logo_cache
                if encontrado and corners is not None:
                    self.logo_det.desenhar(frame, corners, conf_logo)

            # ── HUD ──────────────────────────────────────────────────────────
            logo_ok = self._logo_cache[0]
            desenhar_hud(frame, fps, n_pessoas, n_rostos,
                         n_objetos, ultimo_gesto, descricao, logo_ok)

            janela.mostrar(frame)
            if janela.checar_saida():
                break

        self.cam.stop()
        if self.landmarker:
            self.landmarker.close()
        janela.fechar()
        print("👋 Encerrado.")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cam_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if not YOLO_OK:
        print("⚠️  Instale: pip install ultralytics")
        sys.exit(1)
    detector = Detector(camera_id=cam_id)
    detector.rodar()
