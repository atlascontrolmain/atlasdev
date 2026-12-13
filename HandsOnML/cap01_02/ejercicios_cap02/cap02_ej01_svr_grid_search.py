from pathlib import Path
print(Path(__file__).resolve())         # ruta completa del script
print(Path(__file__).resolve().parent)  # carpeta donde vive el script
print(Path.cwd())                       # carpeta desde donde lo ejecutas