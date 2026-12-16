import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parents[2]

ROBOT = BASE_DIR / "tools" / "robot.jar"
CPO = BASE_DIR / "src" / "cpo.ttl"
CATALOG = BASE_DIR / "src" / "catalog-v001.xml"
OUTPUT = BASE_DIR / "generated" / "cpo_cco_merged.owl"


def main():
    print("=" * 60)
    print("MERGING CPO WITH CCO")
    print("=" * 60)

    command = [
        "java", "-jar", str(ROBOT),
        "merge",
        "--input", str(CPO),
        "--catalog", str(CATALOG),
        "--output", str(OUTPUT)
    ]

    result = subprocess.run(command, cwd=REPO_DIR)

    if result.returncode != 0 or not OUTPUT.exists():
        print("CPO + CCO merge failed.")
        raise SystemExit(1)

    print("\nCPO + CCO merge completed.")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()