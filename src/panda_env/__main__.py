"""Command-line entry point for the Panda environment viewer."""

from panda_env.environment import PandaEnvironment
from panda_env.viewer import run_viewer


def main() -> None:
    """Create the default Panda environment and open its viewer."""
    run_viewer(PandaEnvironment())


if __name__ == "__main__":
    main()
