import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run(script_name):
    script_path = os.path.join(BASE_DIR, script_name)
    print(f"\n Ejecutando: {script_name}")
    subprocess.run([sys.executable, script_path], check=True)

def main():
    print("\n INICIANDO PIPELINE \n")

    run("extraer_frames.py")

    run("deteccion_personas.py")

    run("generar_embeddings_sara.py")

    run("generar_embeddings_nosara.py")

    run("entrenar_clasificador.py")

    print("\n PIPELINE FINALIZADO")

if __name__ == "__main__":
    main()
