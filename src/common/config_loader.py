
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config" / "params.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    """
    Charge la configuration globale depuis config/params.yaml.
    Le résultat est mis en cache.
    """
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {CONFIG_FILE}"
        )

    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration YAML invalide ou vide : {CONFIG_FILE}"
        )

    return config


def get_config() -> dict:
    """Retourne toute la configuration."""
    return load_config()


def get_value(key: str, default: Any = None) -> Any:
    """
    Récupère une valeur avec une notation par points.

    Exemple : get_value("simulation.api_url")
    """
    value = load_config()

    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]

    return value


def get_path(key: str) -> Path:
    """
    Récupère un chemin défini dans le YAML et le transforme
    en chemin absolu depuis la racine du projet.
    """
    value = get_value(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Chemin absent ou invalide dans la configuration : {key}"
        )

    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()
