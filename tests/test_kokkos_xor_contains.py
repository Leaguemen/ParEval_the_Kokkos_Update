from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = REPO_ROOT / "drivers" / "cpp" / "benchmarks" / "search" / "39_search_xor_contains" / "kokkos.cc"


class KokkosXorContainsTests(unittest.TestCase):
    def test_init_allocates_x_view(self):
        harness = HARNESS.read_text()
        self.assertIn(
            'ctx->x = Kokkos::View<int*>("x", DRIVER_PROBLEM_SIZE);',
            harness,
        )
        self.assertNotIn(
            'ctx->x_host = Kokkos::View<int*>("x", DRIVER_PROBLEM_SIZE);',
            harness,
        )


if __name__ == "__main__":
    unittest.main()
