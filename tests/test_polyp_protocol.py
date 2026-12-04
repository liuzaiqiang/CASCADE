"""CPU-only regression of path, sample pairing, and paper split counts."""
import tempfile
import unittest
from pathlib import Path
from lib.polyp_protocol import PAPER_TEST_COUNTS, canonical_test_name, inspect_paper_protocol, pair_index

class PolypProtocolTests(unittest.TestCase):
    def make_pairs(self, root, count):
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir()
        for i in range(count):
            (root / "images" / ("{}.jpg".format(i))).write_bytes("{}:{}".format(root.name, i).encode())
            (root / "masks" / ("{}.png".format(i))).write_bytes(b"mask")

    def test_both_documented_profiles(self):
        for n, clinic in ((1448, 64), (1450, 62)):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                train, test = root / "cascade_polyp_TrainDataset", root / "cascade_polyp_TestDataset"
                self.make_pairs(train, n)
                expected = dict(PAPER_TEST_COUNTS, **{"CVC-ClinicDB": clinic})
                for name, count in expected.items():
                    self.make_pairs(test / name, count)
                self.assertEqual(inspect_paper_protocol(train, test), dict(train=n, validation=0, **expected))
                target = test / "Kvasir" / "images" / "0.jpg"
                original = target.read_bytes()
                target.write_bytes((train / "images" / "0.jpg").read_bytes())
                with self.assertRaisesRegex(ValueError, "overlap"):
                    inspect_paper_protocol(train, test)
                target.write_bytes(original)
                (test / "CVC-ClinicDB" / "images" / "extra.jpg").write_bytes(b"extra")
                (test / "CVC-ClinicDB" / "masks" / "extra.png").write_bytes(b"mask")
                with self.assertRaisesRegex(ValueError, "expected"):
                    inspect_paper_protocol(train, test)

    def test_pairing_and_aliases(self):
        self.assertEqual(canonical_test_name("ColonDB"), "CVC-ColonDB")
        self.assertEqual(canonical_test_name("EndoScene"), "CVC-300")
        self.assertEqual(canonical_test_name("ETIS"), "ETIS-LaribPolypDB")
        with self.assertRaises(ValueError):
            canonical_test_name("unknown")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_pairs(root, 2)
            self.assertEqual(len(pair_index(root)), 2)
            (root / "masks" / "0.png").unlink()
            with self.assertRaisesRegex(ValueError, "unmatched"):
                pair_index(root)

if __name__ == "__main__":
    unittest.main()
