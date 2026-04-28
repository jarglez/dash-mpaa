from src.app import create_app
import os


def _get_env_bool(env: str, default: bool = False) -> bool:
  v_env = os.getenv(env)
  if v_env == None:
    return default
  match v_env.lower():
    case "true" | "t" | "1" | "yes" | "on" | "si":
      return True
    case _:
      return default


debug_test = _get_env_bool("DEBUG_MODE")
reloader = _get_env_bool("RELOADER")

app = create_app()

if __name__ == "__main__":
  if debug_test:
    print("------------------ DEBUG MODE ENABLE ------------------")
  app.run(debug=debug_test, use_reloader=reloader)
