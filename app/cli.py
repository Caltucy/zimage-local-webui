from __future__ import annotations

import argparse
import getpass

from .auth import save_password_config
from .config import Settings


def ensure_password(settings: Settings) -> None:
    if settings.password_config_path.is_file():
        return
    print("First launch: set the shared LAN password.")
    while True:
        password = getpass.getpass("Password (at least 8 characters): ")
        confirmation = getpass.getpass("Confirm password: ")
        if len(password) < 8:
            print("Password must contain at least 8 characters.")
            continue
        if password != confirmation:
            print("Passwords do not match.")
            continue
        save_password_config(settings.password_config_path, password)
        print(f"Password configured in {settings.password_config_path}")
        return


def check(settings: Settings) -> None:
    settings.initialize_directories()
    settings.validate_runtime()
    if not (settings.static_dir / "index.html").is_file():
        raise RuntimeError(f"Missing frontend: {settings.static_dir / 'index.html'}")
    print(f"Runtime ready: {settings.executable_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure and validate Z-Image Local")
    parser.add_argument("command", choices=("ensure-password", "check"))
    args = parser.parse_args()
    settings = Settings.default()
    if args.command == "ensure-password":
        ensure_password(settings)
    else:
        check(settings)


if __name__ == "__main__":
    main()
