import libewald


def test_hello(capfd):
    assert libewald.hello() == 42
    assert capfd.readouterr().out == "hello from libewald\n"
