"""Command-line entry point; implementation: deployment.robot.twin."""

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deployment.robot.twin import main

    raise SystemExit(main())
"""Command-line entry point; implementation: deployment.robot.control."""

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deployment.robot.control import main

    raise SystemExit(main())
