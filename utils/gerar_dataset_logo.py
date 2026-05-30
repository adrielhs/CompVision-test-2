"""
Gera dataset aumentado do logotipo Formar para treinamento do detector ORB/SIFT.
Cria variações com diferentes escalas, rotações, iluminações e perspectivas.
"""

import cv2
import numpy as np
import os

LOGO_PATH  = os.path.join(os.path.dirname(__file__), "../dados/formar_logo/logo_original.png")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "../dados/formar_logo/augmented")

def gerar(n_por_tipo=30):
    os.makedirs(OUT_DIR, exist_ok=True)
    logo = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise FileNotFoundError(f"Logo não encontrado em {LOGO_PATH}")

    # Converte para BGR se tiver alpha
    if logo.shape[2] == 4:
        alpha = logo[:, :, 3:4] / 255.0
        bg    = np.ones_like(logo[:, :, :3]) * 255
        logo  = (logo[:, :, :3] * alpha + bg * (1 - alpha)).astype(np.uint8)

    h, w = logo.shape[:2]
    idx  = 0

    def salvar(img):
        nonlocal idx
        cv2.imwrite(os.path.join(OUT_DIR, f"logo_{idx:04d}.png"), img)
        idx += 1

    # ── Original
    salvar(logo.copy())

    # ── Escalas
    for s in np.linspace(0.3, 2.0, n_por_tipo):
        resized = cv2.resize(logo, (max(10, int(w*s)), max(10, int(h*s))))
        salvar(resized)

    # ── Rotações
    for ang in np.linspace(-45, 45, n_por_tipo):
        M   = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
        rot = cv2.warpAffine(logo, M, (w, h), borderValue=(255,255,255))
        salvar(rot)

    # ── Brilho
    for beta in np.linspace(-80, 80, n_por_tipo):
        bright = np.clip(logo.astype(np.int16) + int(beta), 0, 255).astype(np.uint8)
        salvar(bright)

    # ── Contraste
    for alpha in np.linspace(0.5, 2.0, n_por_tipo):
        contra = np.clip(logo.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        salvar(contra)

    # ── Blur (simulando desfoque de câmera)
    for k in range(1, min(n_por_tipo, 10), 2):
        blurred = cv2.GaussianBlur(logo, (k*2+1, k*2+1), 0)
        salvar(blurred)

    # ── Perspectiva
    for _ in range(n_por_tipo):
        pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
        desloc = w * 0.15
        pts2 = pts1 + np.random.uniform(-desloc, desloc, pts1.shape).astype(np.float32)
        M    = cv2.getPerspectiveTransform(pts1, pts2)
        warp = cv2.warpPerspective(logo, M, (w, h), borderValue=(255,255,255))
        salvar(warp)

    # ── Ruído
    for _ in range(n_por_tipo):
        noise = np.random.randint(-30, 30, logo.shape, dtype=np.int16)
        noisy = np.clip(logo.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        salvar(noisy)

    # ── Flip horizontal
    salvar(cv2.flip(logo, 1))

    print(f"✅ {idx} imagens geradas em {OUT_DIR}")
    return idx

if __name__ == "__main__":
    gerar()
