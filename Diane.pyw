import base64
import os
import subprocess
import sys
from pathlib import Path


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def launch():
    root = Path(__file__).resolve().parent
    if os.name != 'nt':
        subprocess.run([sys.executable, str(root / 'main.py')], cwd=root)
        return
    python = Path(sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')
    command = f"Set-Location -LiteralPath {quote(root)}; & {quote(python)} {quote(root / 'main.py')}"
    encoded = base64.b64encode(command.encode('utf-16-le')).decode('ascii')
    shell = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'WindowsPowerShell' / 'v1.0' / 'powershell.exe'
    subprocess.Popen([str(shell), '-NoLogo', '-NoExit', '-EncodedCommand', encoded], cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE)


if __name__ == '__main__':
    launch()
