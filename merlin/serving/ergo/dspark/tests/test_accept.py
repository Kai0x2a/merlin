from merlin.serving.ergo.dspark.accept import SpecOut, accept_len


def test_accept_len():
    assert accept_len([5, 6, 7], [5, 6, 7, 8]) == 3
    assert accept_len([5, 6, 7], [5, 9, 7, 8]) == 1
    assert accept_len([5, 6, 7], [4, 6, 7, 8]) == 0
    assert accept_len([], [4]) == 0
    assert accept_len(None, [4]) == 0
    s = SpecOut([1, 2], [3])
    assert s.tokens == [1, 2] and s.drafts == [3] and tuple(s) == ([1, 2], [3])
