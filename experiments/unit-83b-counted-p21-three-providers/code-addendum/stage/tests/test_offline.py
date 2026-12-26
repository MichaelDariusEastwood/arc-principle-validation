"""The code's own tests run offline (344-55, step 4; SD-119): in the test process no key is visible and no network
connection can be opened, so no test can call a provider, read a key or reach an address. Run with --offline; without
it these tests fail, which is the point."""
import os
import socket
import urllib.request

from p21b import lane, osf


def test_the_run_is_offline_and_no_real_key_is_visible():
    assert os.environ.get('P21B_OFFLINE_TESTS') == '1', 'run the tests with --offline'
    for name, value in os.environ.items():
        if any(word in name.upper() for word in ('KEY', 'TOKEN', 'SECRET')):
            assert value == 'not-a-key', name


def test_no_network_connection_can_be_opened():
    for attempt in (lambda: socket.create_connection(('api.anthropic.com', 443), timeout=1),
                    lambda: urllib.request.urlopen('https://api.openai.com/v1/models', timeout=1),
                    lambda: lane.explorer_fetch('https://mempool.space/api/blocks/tip/height'),
                    lambda: osf.public_get('https://api.osf.io/v2/registrations/4hk32/')):
        try:
            attempt()
        except Exception as exc:
            assert 'refuses every network connection' in str(exc) or 'NetworkRefused' in type(exc).__name__ or \
                'refuses' in repr(getattr(exc, 'reason', '')), repr(exc)
        else:
            raise AssertionError('a network connection was opened in the offline run')
