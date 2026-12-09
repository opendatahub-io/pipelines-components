"""KFP model Secret mappings shared by the AutoRAG pipelines."""

from kfp.kubernetes import use_secret_as_env

MAAS_SECRET_KEYS = {"MAAS_BASE_URL": "MAAS_BASE_URL", "MAAS_API_KEY": "MAAS_API_KEY"}


def mount_direct_model(task, role, secret_name):
    """Inject URL and model ID as required keys, with an optional API key."""
    use_secret_as_env(task, secret_name, {key: f"{role.upper()}_{key}" for key in ("OPENAI_BASE_URL", "OPENAI_MODEL")})
    use_secret_as_env(task, secret_name, {"OPENAI_API_KEY": f"{role.upper()}_OPENAI_API_KEY"}, optional=True)
