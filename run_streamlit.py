# rimport os
import sys
import streamlit.web.cli as stcli

def main():
    """
    Ejecuta 'streamlit run app.py' tanto en modo normal como dentro de un ejecutable PyInstaller.
    """

    # Cuando está congelado como .exe, PyInstaller define sys._MEIPASS
    if hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))

    app_path = os.path.join(base_path, "app.py")

    if not os.path.exists(app_path):
        print(f"ERROR: No se encontró app.py en: {app_path}")
        sys.exit(1)

    # Simular: streamlit run app.py
    sys.argv = ["streamlit", "run", app_path]
    stcli.main()

if __name__ == "__main__":
    main()

