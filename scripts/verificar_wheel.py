"""Confere que o wheel em dist/ traz o código do pacote.

A 0.1.2 foi publicada com um wheel sem nenhum módulo; esta checagem roda na
integração contínua antes de qualquer publicação.

Uso: python scripts/verificar_wheel.py [dist]
"""

import sys
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
ESPERADOS = {p.relative_to(SRC).as_posix() for p in SRC.glob("quantumwalksimulation/**/*.py")}


def main() -> int:
    pasta = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels = sorted(pasta.glob("*.whl"))
    if len(wheels) != 1:
        print(f"esperava um wheel em {pasta}, encontrei {len(wheels)}")
        return 1
    if not ESPERADOS:
        print(f"nenhum módulo encontrado em {SRC}")
        return 1
    nomes = set(zipfile.ZipFile(wheels[0]).namelist())
    faltando = sorted(ESPERADOS - nomes)
    if faltando:
        print(f"{wheels[0].name} sem: {', '.join(faltando)}")
        return 1
    print(f"{wheels[0].name}: os {len(ESPERADOS)} módulos de src/ estão no wheel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
