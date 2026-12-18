"""Shared defaults for non-interactive runs."""
import os

VERSION = 'AQUA-V5.9'


def cycles_enabled():
    flag = os.getenv('AQUA_DONGU', '0')
    if flag not in ('0', '1'):
        raise ValueError('AQUA_DONGU 0 veya 1 olmalı')
    return flag == '1'
