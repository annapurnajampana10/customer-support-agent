from supportagent.cli import main


def test_cli_single_question(capsys):
    main(["Do you deliver on Sundays?"])
    assert "Sunday" in capsys.readouterr().out
