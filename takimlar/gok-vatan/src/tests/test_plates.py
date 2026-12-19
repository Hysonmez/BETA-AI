import pytest

from plakaoku.plates import formatPlate, isValidTrPlate, levenshtein, normalizeTr
from plakaoku.voter import PlateVoter, charMajority


@pytest.mark.parametrize("text", ["34ABC123", "06AB1234", "35A12345", "01ZZ999", "81TUV07", "59K1234"])
def testValidTurkishPlatesAreAccepted(text):
    assert isValidTrPlate(text)
    assert normalizeTr(text, 0.9) == (text, 0.9)


@pytest.mark.parametrize("text", ["82ABC123", "00AB123", "34QW123", "34ABCD12", "ABC12345", "341234", "OTOPARK12", ""])
def testInvalidFormatsAreRejected(text):
    assert not isValidTrPlate(text)
    assert normalizeTr(text, 0.9)[0] != text or text == ""


def testLookAlikeCharactersAreRepairedByPosition():
    assert normalizeTr("34ABC1Z3", 1.0)[0] == "34ABC123"
    assert normalizeTr("O6AB1234", 1.0)[0] == "06AB1234"
    assert normalizeTr("34A8C123", 1.0)[0] == "34ABC123"


def testEveryRepairLowersConfidence():
    clean = normalizeTr("34ABC123", 1.0)[1]
    assert normalizeTr("34ABC1Z3", 1.0)[1] < clean


def testSignTextNeverBecomesAPlate():
    for sign in ("OTOPARK", "PERON12", "A104", "KAPI3", "DEPO07", "30"):
        assert normalizeTr(sign, 0.99) == ("", 0.0)


def testFormatAndDistanceHelpers():
    assert formatPlate("34abc123") == "34 ABC 123"
    assert levenshtein("34ABC123", "34ABC128") == 1
    assert levenshtein("", "ABC") == 3
    assert charMajority(["34ABC123", "34ABC128", "34ABC123"]) == "34ABC123"


def testVoterConfirmsOnlyAfterEnoughConsistentReads():
    clock = iter(range(100))
    voter = PlateVoter(now=lambda: next(clock) * 0.1)
    assert [voter.vote("34ABC123", 0.95)[0] for _ in range(3)] == [None, None, None]
    assert voter.vote("34ABC123", 0.95) == ("34ABC123", pytest.approx(0.95))


def testVoterOutvotesASingleMisread():
    clock = iter(range(100))
    voter = PlateVoter(now=lambda: next(clock) * 0.1)
    reads = ["34ABC123", "34ABC128", "34ABC123", "34ABC123", "34ABC123"]
    assert [voter.vote(r, 0.9)[0] for r in reads][-1] == "34ABC123"


def testVoterForgetsOldVotes():
    now = [0.0]
    voter = PlateVoter(now=lambda: now[0], voteTtlSec=4.0)
    for _ in range(3): voter.vote("34ABC123", 0.95)
    now[0] = 10.0
    assert voter.vote("34ABC123", 0.95)[0] is None
