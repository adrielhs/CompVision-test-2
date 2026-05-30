"""
Detecta automaticamente o índice correto da câmera e salva em camera_index.txt.
Execute na raiz do projeto se a câmera não abrir: python fix_camera.py

Contexto: no Lenovo IdeaPad 3 com Linux, /dev/video0 costuma ser um dispositivo
de metadados V4L2. A webcam real geralmente está em /dev/video2 (índice 2).
"""
import cv2, subprocess, os, sys

print("Detectando câmera...\n")

# Tenta listar dispositivos V4L2
try:
    saida = subprocess.run(
        ["v4l2-ctl", "--list-devices"],
        capture_output=True, text=True, timeout=5
    ).stdout
    if saida:
        print("Dispositivos V4L2 encontrados:")
        print(saida)
except (FileNotFoundError, subprocess.TimeoutExpired):
    print("(v4l2-ctl não disponível — testando índices diretamente)\n")

# Testa índices 0 a 5
funcionando = []
for idx in range(6):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            print(f"  ✅ Índice {idx}: {w}x{h} — FUNCIONA")
            funcionando.append(idx)
        else:
            print(f"  ⚠  Índice {idx}: abre mas não retorna frames")
    else:
        print(f"  ✗  Índice {idx}: não abre")
    cap.release()

print()
if funcionando:
    idx_escolhido = funcionando[0]
    print(f"✅ Câmera detectada no índice {idx_escolhido}")
    with open("camera_index.txt", "w") as f:
        f.write(str(idx_escolhido))
    print(f"   Índice salvo em camera_index.txt")
    print(f"   O detector.py lerá esse arquivo automaticamente.")
else:
    print("❌ Nenhuma câmera encontrada com imagem válida.")
    print()
    print("Possíveis causas no Arch Linux:")
    print("  1. Usuário não está no grupo 'video':")
    print("       sudo usermod -aG video $USER")
    print("       (faça logout e login novamente)")
    print()
    print("  2. Módulo da câmera não carregado:")
    print("       sudo modprobe uvcvideo")
    print()
    print("  3. Outra aplicação está usando a câmera (feche o navegador/Discord)")