"""
Baixa modelos necessários para o detector.
Execute UMA vez na raiz do projeto: python setup_modelos.py
"""
import urllib.request, os, sys
from pathlib import Path

def baixar(url, dest, nome):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  ✅ {nome} já existe ({dest.stat().st_size // 1024} KB)")
        return True
    print(f"  ⬇  Baixando {nome}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            baixado = 0
            while chunk := r.read(8192):
                f.write(chunk)
                baixado += len(chunk)
                if total:
                    pct = baixado * 100 // total
                    print(f"\r     {pct}% ({baixado//1024} KB)", end="", flush=True)
        print(f"\r  ✅ {nome} salvo em {dest} ({dest.stat().st_size // 1024} KB)")
        return True
    except Exception as e:
        print(f"\n  ❌ Falhou: {e}")
        if dest.exists(): dest.unlink()
        return False

print("=" * 50)
print("Setup de modelos — detector_formar")
print("=" * 50)

# YuNet — detector de rosto (preciso, rápido, sem GPU)
# Releases do opencv_zoo no GitHub
yunet_urls = [
    "https://github.com/opencv/opencv_zoo/releases/download/v1.0.0/face_detection_yunet_2023mar.onnx",
    "https://raw.githubusercontent.com/opencv/opencv_zoo/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
yunet_ok = False
for url in yunet_urls:
    if baixar(url, "dados/face_detection_yunet_2023mar.onnx", "YuNet (detector de rosto)"):
        yunet_ok = True
        break

# HSEmotion — baixado automaticamente pelo próprio pacote na primeira execução
print()
print("  ℹ️  O modelo de emoções (HSEmotion) será baixado automaticamente")
print("     na primeira execução do detector.")

print()
print("=" * 50)
if yunet_ok:
    print("✅ Setup concluído. Execute: python detector.py")
else:
    print("⚠  YuNet não foi baixado (sem internet?).")
    print("   O detector usará Haar cascade como fallback automaticamente.")
    print("   Execute assim mesmo: python detector.py")
print("=" * 50)