"""The .env file (API keys, Telegram token) must stay private."""
from bot.live import env_file_too_open


def test_env_file_too_open(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KRAKEN_API_KEY=x\n")
    env.chmod(0o644)
    assert env_file_too_open(str(env))
    env.chmod(0o600)
    assert not env_file_too_open(str(env))
    assert not env_file_too_open(str(tmp_path / "missing"))
