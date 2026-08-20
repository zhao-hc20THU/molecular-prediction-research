import pytest

from expansionrx_gpu.cli import COMMANDS, build_parser, main


def test_public_command_contract_is_complete():
    assert COMMANDS == (
        "status-pass1",
        "build-pass1-snapshot",
        "launch-gpu-development",
        "status-training",
        "resume-failed",
        "freeze-development",
        "evaluate-inhouse",
    )


def test_every_public_command_parses():
    parser = build_parser()
    for command in COMMANDS:
        argv = (
            [command, "--freeze-manifest", "freeze.json"]
            if command == "evaluate-inhouse"
            else [command]
        )
        assert parser.parse_args(argv).command == command


def test_evaluation_cli_requires_route_snapshot_and_rejects_legacy_csvs():
    with pytest.raises(SystemExit):
        main(
            [
                "evaluate-inhouse",
                "--freeze-manifest",
                "freeze.json",
                "--labels-path",
                "labels.csv",
                "--output-directory",
                "evaluation",
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "evaluate-inhouse",
                "--freeze-manifest",
                "freeze.json",
                "--frozen-route-output",
                "route",
                "--feature-snapshot",
                "features",
                "--labels-path",
                "labels.csv",
                "--output-directory",
                "evaluation",
                "--xgboost-full-predictions",
                "forged.csv",
            ]
        )
