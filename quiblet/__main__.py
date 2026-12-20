"""Run the local Bonsai investigator or prepare its public benchmark."""

import sys


def main():
    if sys.argv[1:2] == ["screen"]:
        from .screen import main as screen

        del sys.argv[1]
        return screen()
    from .overnight import main as investigate

    return investigate()


if __name__ == "__main__":
    main()
