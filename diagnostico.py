"""
Script de diagnóstico — roda na raiz do projeto detector_formar.
Testa cada componente de forma isolada e aponta o problema exato.
"""
import sys, os
from pathlib import Path

SEP = "─" * 55

def ok(msg):  print(f"  ✅  {msg}")
def err(msg): print(f"  ❌  {msg}")
def info(msg):print(f"  ℹ️   {msg}")

# ────────────────────────────────────────────────────────
print(SEP)
print("1. PYTHON / PACOTES")
print(SEP)

info(f"Python {sys.version.split()[0]}  |  {sys.executable}")

for pkg in ["cv2", "numpy", "mediapipe", "torch", "hsemotion", "timm"]:
    try:
        m = __import__(pkg)
        ver = getattr(m, "__version__", "?")
        ok(f"{pkg} {ver}")
    except ImportError as e:
        err(f"{pkg} — NÃO instalado: {e}")

# ────────────────────────────────────────────────────────
print()
print(SEP)
print("2. MEDIAPIPE — API")
print(SEP)

try:
    import mediapipe as mp
    try:
        fm = mp.solutions.face_mesh
        ok("mp.solutions.face_mesh acessível (API legada)")
        try:
            det = fm.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)
            ok("FaceMesh instanciado com sucesso")
            det.close()
        except Exception as e:
            err(f"FaceMesh falhou ao instanciar: {e}")
    except AttributeError:
        err("mp.solutions NÃO existe (versão nova sem API legada)")
        info("Solução: pip install 'mediapipe==0.10.9' --break-system-packages")
except ImportError:
    err("mediapipe não instalado")

# ────────────────────────────────────────────────────────
print()
print(SEP)
print("3. MEDIAPIPE — DETECÇÃO DE ROSTO EM IMAGEM SINTÉTICA")
print(SEP)

try:
    import mediapipe as mp
    import numpy as np, cv2

    # Cria imagem sintética com um rosto simples (elipse + olhos) para testar pipeline
    img = np.ones((480, 640, 3), dtype=np.uint8) * 200
    # Rosto (elipse)
    cv2.ellipse(img, (320, 240), (80, 100), 0, 0, 360, (200, 170, 140), -1)
    # Olhos
    cv2.circle(img, (290, 220), 12, (50, 50, 50), -1)
    cv2.circle(img, (350, 220), 12, (50, 50, 50), -1)
    # Boca
    cv2.ellipse(img, (320, 280), (30, 12), 0, 0, 180, (120, 60, 60), -1)

    fm   = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.3)
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res  = fm.process(rgb)
    if res.multi_face_landmarks:
        ok(f"Rosto detectado na imagem sintética ({len(res.multi_face_landmarks[0].landmark)} landmarks)")
    else:
        info("Rosto sintético NÃO detectado (esperado — imagem é simples demais)")
        info("Para testar de verdade, aponte a câmera e verifique o log ao vivo")
    fm.close()
except Exception as e:
    err(f"Teste de detecção falhou: {e}")

# ────────────────────────────────────────────────────────
print()
print(SEP)
print("4. HSEMOTION + TIMM")
print(SEP)

try:
    import torch
    _orig = torch.load
    torch.load = lambda *a, **kw: _orig(*a, **{**kw, "weights_only": False})

    from hsemotion.facial_emotions import HSEmotionRecognizer
    import numpy as np, cv2
    fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew", device="cpu")
    ok("HSEmotionRecognizer carregado")

    face = np.random.randint(50, 200, (80, 80, 3), dtype=np.uint8)
    emo, scores = fer.predict_emotions(face, logits=False)
    ok(f"predict_emotions retornou: '{emo}'  (scores shape: {scores.shape})")
except Exception as e:
    err(f"HSEmotion falhou: {e}")
    import timm
    info(f"timm versão instalada: {timm.__version__}  (precisa ser 0.9.x)")
    info("Solução: pip install 'timm==0.9.16' --break-system-packages")

# ────────────────────────────────────────────────────────
print()
print(SEP)
print("5. LOGO — PATH E KEYPOINTS")
print(SEP)

# Tenta encontrar a logo em vários lugares comuns
candidatos = [
    Path("dados/formar_logo/logo_original.png"),
    Path("../dados/formar_logo/logo_original.png"),
    Path("utils/../dados/formar_logo/logo_original.png"),
    *list(Path(".").rglob("logo_original.png")),
    *list(Path(".").rglob("logo*.png")),
    *list(Path(".").rglob("formar*.png")),
]
# Remove duplicatas
vistos = set()
candidatos_unicos = []
for c in candidatos:
    r = str(c.resolve())
    if r not in vistos:
        vistos.add(r)
        candidatos_unicos.append(c)

logo_path = None
for c in candidatos_unicos:
    existe = c.exists()
    status = "✅" if existe else "  "
    print(f"  {status}  {c.resolve()}")
    if existe and logo_path is None:
        logo_path = c

if logo_path is None:
    err("Logo NÃO encontrada em nenhum caminho testado")
    info("Coloque a logo em:  <raiz_projeto>/dados/formar_logo/logo_original.png")
else:
    ok(f"Logo encontrada em: {logo_path.resolve()}")
    try:
        import cv2
        img = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
        info(f"Dimensões: {img.shape}")
        gray = cv2.cvtColor(img[:,:,:3] if img.shape[2]==4 else img, cv2.COLOR_BGR2GRAY)
        orb  = cv2.ORB_create(nfeatures=1500)
        kp, desc = orb.detectAndCompute(gray, None)
        if len(kp) >= 8:
            ok(f"ORB extraiu {len(kp)} keypoints (suficiente para detecção)")
        elif len(kp) >= 4:
            info(f"ORB extraiu {len(kp)} keypoints (pouco — logo pode ser simples demais)")
        else:
            err(f"ORB extraiu apenas {len(kp)} keypoints — logo muito simples para ORB")
            info("Considere usar um logo com mais detalhes/texturas, ou aumentar resolução")
    except Exception as e:
        err(f"Erro ao processar logo: {e}")

# ────────────────────────────────────────────────────────
print()
print(SEP)
print("6. CÂMERA")
print(SEP)

try:
    import cv2
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            ok(f"Câmera 0 abrindo  |  frame: {frame.shape}")
        else:
            err("Câmera 0 abre mas não retorna frames")
    else:
        err("Câmera 0 NÃO abre — tente índice 1 ou verifique permissões")
        info("No Arch: verifique se o usuário está no grupo 'video': groups $USER")
    cap.release()
except Exception as e:
    err(f"Erro ao acessar câmera: {e}")

print()
print(SEP)
print("Diagnóstico concluído.")
print(SEP)