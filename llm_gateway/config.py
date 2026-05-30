from __future__ import annotations
from dataclasses import dataclass
import os
import yaml
from dotenv import load_dotenv


# --- typed config shapes ---

@dataclass
class ProviderConfig:
    """one entry from models.yaml, fully resolved — no env var names left, just the actual values."""
    provider:     str
    model:        str
    base_url:     str | None
    api_key:      str | None
    base_url_env: str | None = None
    api_key_env:  str | None = None

    def __repr__(self) -> str:
        key_hint = f"...{self.api_key[-4:]}" if self.api_key else "None"
        return (
            f"ProviderConfig(provider={self.provider!r}, model={self.model!r}, "
            f"base_url={self.base_url!r}, api_key={key_hint!r})"
        )


@dataclass
class ArchConfig:
    """a whole arch block from models.yaml with all its chat and embed providers ready to go."""
    name:  str
    chat:  list[ProviderConfig]
    embed: list[ProviderConfig]

    def __repr__(self) -> str:
        return (
            f"ArchConfig(name={self.name!r}, "
            f"chat={self.chat}, embed={self.embed})"
        )


# --- env loading ---

def load_env(
    required: list[str] = [],
    optional: dict[str, str] = {},
) -> dict[str, str]:
    """loads .env, blows up if any required keys are missing, falls back to defaults for optional ones."""
    load_dotenv()

    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise EnvironmentError(f"Missing required env vars: {missing}")

    result = {k: os.environ[k] for k in required}
    for k, default in optional.items():
        result[k] = os.getenv(k, default)

    return result


# --- yaml loading ---

def _resolve_env_key(cfg: dict, field: str) -> str | None:
    # looks up the env var whose name is stored in cfg[field].
    # returns None if the field isn't there, raises if the var it points to isn't set.
    env_var_name = cfg.get(field)
    if not env_var_name:
        return None
    value = os.getenv(env_var_name)
    if value is None:
        raise EnvironmentError(
            f"models.yaml references '{env_var_name}' (via {field}) "
            f"but it is not set in your environment."
        )
    return value


def _parse_entries(entries: list[dict]) -> list[ProviderConfig]:
    return [
        ProviderConfig(
            provider     = e["provider"],
            model        = e["model"],
            base_url     = _resolve_env_key(e, "base_url_env"),
            api_key      = _resolve_env_key(e, "api_key_env"),
            base_url_env = e.get("base_url_env"),
            api_key_env  = e.get("api_key_env"),
        )
        for e in entries
    ]


def load_arch(models_yaml_path: str, arch: str) -> ArchConfig:
    """reads your models.yaml, grabs the arch you asked for, resolves all the env vars, gives you back a typed config."""
    load_dotenv()

    if not os.path.exists(models_yaml_path):
        raise FileNotFoundError(f"models.yaml not found at: {models_yaml_path}")

    with open(models_yaml_path) as f:
        data = yaml.safe_load(f)

    if arch not in data:
        raise KeyError(
            f"Arch '{arch}' not found in {models_yaml_path}. "
            f"Available: {list(data.keys())}"
        )

    raw = data[arch]

    return ArchConfig(
        name  = arch,
        chat  = _parse_entries(raw.get("chat",  [])),
        embed = _parse_entries(raw.get("embed", [])),
    )


def list_archs(models_yaml_path: str) -> list[str]:
    """just gives you the list of arch names in your models.yaml."""
    if not os.path.exists(models_yaml_path):
        raise FileNotFoundError(f"models.yaml not found at: {models_yaml_path}")
    with open(models_yaml_path) as f:
        data = yaml.safe_load(f)
    return list(data.keys())
