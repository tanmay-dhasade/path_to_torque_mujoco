"""Launch the Panda MuJoCo scene and interactive viewer."""

from panda_env.environment import PandaEnvironment
from panda_env.viewer import run_viewer


def main() -> None:
    """Construct the default environment and run its viewer loop."""
    run_viewer(PandaEnvironment())


if __name__ == "__main__":
    main()
