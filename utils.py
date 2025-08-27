import os


def get_bool_env(var_name, default=False):
    val = os.getenv(var_name)
    if val is None:
        return default
    return val.lower() in ["1", "true", "yes", "on"]


def get_int_env(var_name, default=0):
    try:
        return int(os.getenv(var_name, default))
    except ValueError:
        return default
