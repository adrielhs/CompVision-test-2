"""
Detector do logotipo Formar usando ORB + FLANN + Homografia.
Funciona sem GPU. Resistente a escala, rotação, iluminação e perspectiva.

Path resolvido com Path(__file__).resolve() — imune a cwd diferente.
CLAHE aplicado no logo e nos frames para melhor matching em luz variável.
Fallback BFMatcher caso FLANN falhe.
Validação geométrica (área mínima + convexidade) para eliminar falsos positivos.
"""

import cv2
import numpy as np
from pathlib import Path

_BASE = Path(__file__).resolve().parent

# Tenta encontrar a logo em paths relativos ao arquivo .py
_LOGO_CANDIDATOS = [
    _BASE / "../dados/formar_logo/logo_original.png",
    _BASE / "dados/formar_logo/logo_original.png",
    _BASE / "logo_original.png",
]

MIN_MATCH = 8     # mínimo de inliers após RANSAC
MIN_CONF  = 0.25  # confiança mínima (inliers / total bons matches)


class DetectorLogo:
    def __init__(self, logo_path: str | None = None):
        # Resolve o path da logo
        if logo_path:
            resolved = Path(logo_path).resolve()
        else:
            resolved = None
            for c in _LOGO_CANDIDATOS:
                if c.resolve().exists():
                    resolved = c.resolve()
                    break

        if resolved is None or not resolved.exists():
            tentados = "\n  ".join(str(c.resolve()) for c in _LOGO_CANDIDATOS)
            raise FileNotFoundError(
                f"Logo não encontrada. Caminhos testados:\n  {tentados}"
            )

        logo_raw = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
        if logo_raw is None:
            raise RuntimeError(f"cv2.imread falhou para: {resolved}")

        # Remove canal alpha se existir
        if logo_raw.ndim == 3 and logo_raw.shape[2] == 4:
            alpha    = logo_raw[:, :, 3:4] / 255.0
            bg       = np.ones_like(logo_raw[:, :, :3]) * 255
            logo_raw = (logo_raw[:, :, :3] * alpha + bg * (1 - alpha)).astype(np.uint8)

        self.logo_bgr  = logo_raw
        h, w           = logo_raw.shape[:2]
        self.h_logo    = h
        self.w_logo    = w

        # CLAHE melhora contraste local — mais keypoints em logos com áreas uniformes
        self._clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        logo_gray      = cv2.cvtColor(logo_raw, cv2.COLOR_BGR2GRAY)
        logo_enhanced  = self._clahe.apply(logo_gray)

        # Se logo for pequena (< 200px em qualquer dimensão), upscale 2x para mais keypoints
        if min(h, w) < 200:
            logo_enhanced = cv2.resize(logo_enhanced, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
            self._logo_scale = 2.0
        else:
            self._logo_scale = 1.0

        self.orb = cv2.ORB_create(nfeatures=2000)
        self.kp_logo, self.desc_logo = self.orb.detectAndCompute(logo_enhanced, None)

        if self.desc_logo is None or len(self.kp_logo) < 4:
            raise RuntimeError(
                f"Keypoints insuficientes ({len(self.kp_logo or [])}) — "
                "logo muito simples para ORB. Considere usar uma imagem maior."
            )

        # FLANN com LSH (descritores binários ORB)
        self._flann = cv2.FlannBasedMatcher(
            dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1),
            dict(checks=50),
        )
        # BFMatcher como fallback
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        print(f"✅ DetectorLogo: {len(self.kp_logo)} keypoints  |  logo: {resolved.name}"
              f"  ({w}x{h}px" + (f", upscale 2x)" if self._logo_scale == 2.0 else ")"))

    # ── Matching ───────────────────────────────────────────────────────────────

    def _lowe(self, matches, ratio=0.75):
        return [m for m_n in matches if len(m_n) == 2
                for m, n in [m_n] if m.distance < ratio * n.distance]

    def _match(self, desc_frame):
        try:
            bons = self._lowe(self._flann.knnMatch(self.desc_logo, desc_frame, k=2))
            if len(bons) >= MIN_MATCH:
                return bons
        except cv2.error:
            pass
        try:
            return self._lowe(self._bf.knnMatch(self.desc_logo, desc_frame, k=2))
        except cv2.error:
            return []

    # ── Validação geométrica ───────────────────────────────────────────────────

    @staticmethod
    def _area(corners) -> float:
        x, y = corners[:, 0], corners[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    @staticmethod
    def _convexo(corners) -> bool:
        hull = cv2.convexHull(corners.astype(np.float32).reshape(-1, 1, 2))
        return len(hull) == 4

    # ── API pública ────────────────────────────────────────────────────────────

    def detectar(self, frame_gray):
        """
        Retorna (encontrado: bool, corners: np.ndarray | None, confianca: float).
        corners = array (4, 2) com os vértices do logo no frame.
        """
        frame_enh = self._clahe.apply(frame_gray)
        kp_f, desc_f = self.orb.detectAndCompute(frame_enh, None)

        if desc_f is None or len(kp_f) < 4:
            return False, None, 0.0

        bons = self._match(desc_f)
        if len(bons) < MIN_MATCH:
            return False, None, 0.0

        # Ajusta coordenadas se o logo foi upscalado
        s = self._logo_scale
        src = np.float32([
            (self.kp_logo[m.queryIdx].pt[0] / s,
             self.kp_logo[m.queryIdx].pt[1] / s) for m in bons
        ]).reshape(-1, 1, 2)
        dst = np.float32([kp_f[m.trainIdx].pt for m in bons]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            return False, None, 0.0

        inliers   = int(mask.sum()) if mask is not None else 0
        confianca = inliers / max(len(bons), 1)

        if inliers < MIN_MATCH or confianca < MIN_CONF:
            return False, None, 0.0

        corners_logo = np.float32([
            [0, 0], [self.w_logo, 0],
            [self.w_logo, self.h_logo], [0, self.h_logo],
        ]).reshape(-1, 1, 2)
        corners = cv2.perspectiveTransform(corners_logo, H).reshape(-1, 2)

        if self._area(corners) < 400 or not self._convexo(corners):
            return False, None, 0.0

        return True, corners, confianca

    def desenhar(self, frame, corners, confianca):
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, (0, 200, 255), 3)
        x = int(corners[:, 0].min())
        y = int(corners[:, 1].min()) - 10
        if y < 15:
            y = int(corners[:, 1].max()) + 25
        label = f"Formar {confianca:.0%}"
        fonte = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), _ = cv2.getTextSize(label, fonte, 0.75, 2)
        cv2.rectangle(frame, (x, y-th-6), (x+tw+8, y+4), (0, 200, 255), -1)
        cv2.putText(frame, label, (x+4, y), fonte, 0.75, (0, 0, 0), 2)