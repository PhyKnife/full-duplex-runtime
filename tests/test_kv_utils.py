import unittest

from runtime.kv.cache_utils import cache_bytes, cache_length, crop_cache, find_commit_boundary


class _FakeCropCache:
    def __init__(self, n):
        self.n = n

    def crop(self, max_length):
        self.n = min(self.n, max_length)

    def get_seq_length(self):
        return self.n


class TestKvUtils(unittest.TestCase):
    def test_find_commit_boundary(self):
        self.assertEqual(find_commit_boundary([]), 0)
        self.assertEqual(find_commit_boundary(["你好", "，", "世界", "。", "然后"]), 4)
        self.assertEqual(find_commit_boundary(["Hi", " there", "!", " and"]), 3)
        self.assertEqual(find_commit_boundary(["no boundary"]), 0)
        self.assertEqual(find_commit_boundary(["a", "\n", "b"]), 2)

    def test_crop_and_length_from_attribute(self):
        c = _FakeCropCache(10)
        self.assertEqual(cache_length(c), 10)
        crop_cache(c, 4)
        self.assertEqual(cache_length(c), 4)

    def test_crop_without_crop_method(self):
        class _KeyCache:
            def __init__(self):
                class _T:
                    def __init__(self, n):
                        self.shape = (1, 1, n, 8)

                    def __getitem__(self, item):
                        # 模拟 [..., :k, :]：item = (Ellipsis, slice(0, k), slice(None))
                        k = item[1].stop
                        return _T(k)

                self.key_cache = [_T(10)]
                self.value_cache = [_T(10)]
        c = _KeyCache()
        crop_cache(c, 3)
        self.assertEqual(c.key_cache[0].shape[2], 3)

    def test_none_cache(self):
        self.assertIsNone(crop_cache(None, 3))
        self.assertEqual(cache_length(None), 0)
        self.assertEqual(cache_bytes(None), 0)

    def test_cache_bytes_legacy_and_layers(self):
        class _T:
            def __init__(self, n, size=2):
                self.n = n
                self.size = size
            def numel(self):
                return self.n
            def element_size(self):
                return self.size

        class _Legacy:
            key_cache = [_T(10), _T(20)]
            value_cache = [_T(10), _T(20)]

        class _Layer:
            keys = _T(30)
            values = _T(30)

        class _New:
            layers = [_Layer(), _Layer()]

        # 2*(10+20)*2 = 120；2*(30+30)*2 = 240
        self.assertEqual(cache_bytes(_Legacy()), 120)
        self.assertEqual(cache_bytes(_New()), 240)
        self.assertEqual(cache_bytes(object()), 0)


if __name__ == "__main__":
    unittest.main()
