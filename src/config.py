'''Load config.toml: the single place for every tunable value and path.'''

try:                          # Python 3.11+ ships tomllib; 3.10 needs the tomli backport
    import tomllib
except ModuleNotFoundError:   # pragma: no cover
    import tomli as tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    '''Read config.toml and turn every relative path into an absolute one.'''
    with open(PROJECT_ROOT / 'config.toml', 'rb') as f:
        cfg = tomllib.load(f)
    for key, rel in cfg['paths'].items():
        cfg['paths'][key] = str(PROJECT_ROOT / rel)
    return cfg


def resolve_tracking_uri(cfg: dict) -> str:
    '''Anchor a relative sqlite URI to the project root.'''
    uri = cfg['mlflow']['tracking_uri']
    prefix = 'sqlite:///'
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_absolute():
        return prefix + (PROJECT_ROOT / uri[len(prefix):]).as_posix()
    return uri


if __name__ == '__main__':
    print(load_config()['data']['seed'])
