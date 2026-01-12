import unittest
import os
from src import controller

class TestE2E(unittest.TestCase):

    def test_end_to_end_single_gpu(self):
        """
        Runs the full controller lifecycle against the real Runpod API.
        Requires RUN_E2E=true environment variable.
        """
        if os.environ.get("RUN_E2E") != "true":
            self.skipTest("Skipping E2E test. Set RUN_E2E=true to run.")

        print("\n>>> STARTING E2E TEST (SINGLE GPU) <<<")
        try:
            # Run controller with 1 GPU, dry_run=False
            results = controller.main(gpu_count=1, dry_run=False)
            
            # Assertions
            self.assertIsNotNone(results)
            self.assertIn("FINAL RESULTS", results)
            self.assertIn("Avg Tokens/Sec", results)
            self.assertIn("Avg TTFT", results)
            
            print("\n>>> E2E TEST PASSED <<<")
            
        except Exception as e:
            self.fail(f"E2E Test Failed with exception: {e}")

if __name__ == '__main__':
    unittest.main()

