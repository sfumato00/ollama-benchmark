import unittest
from unittest.mock import MagicMock, patch
from src import benchmark
import requests

class TestBenchmark(unittest.TestCase):

    @patch('src.benchmark.requests.get')
    def test_wait_for_service_success(self, mock_get):
        mock_get.return_value.status_code = 200
        self.assertTrue(benchmark.wait_for_service(timeout=1))

    @patch('src.benchmark.requests.get')
    def test_wait_for_service_failure(self, mock_get):
        mock_get.side_effect = requests.exceptions.ConnectionError
        # Reduce timeout to fail fast
        with patch('src.benchmark.time.sleep', return_value=None): # Skip sleep
            self.assertFalse(benchmark.wait_for_service(timeout=0.1))

    @patch('src.benchmark.requests.post')
    def test_benchmark_success(self, mock_post):
        class CaptureHooks(benchmark.BenchmarkHooks):
            def __init__(self):
                self.started = False
                self.run_starts = []
                self.first_tokens = []
                self.run_ends = []
                self.ended = False

            def on_benchmark_start(self, model_name, prompt, num_runs):
                self.started = True

            def on_run_start(self, run_index, is_warmup):
                self.run_starts.append((run_index, is_warmup))

            def on_first_token(self, run_index, elapsed_ms):
                self.first_tokens.append((run_index, elapsed_ms))

            def on_run_end(self, run_index, is_warmup, result, metrics):
                self.run_ends.append((run_index, is_warmup, result, metrics))

            def on_benchmark_end(self, result):
                self.ended = True

        # Mock response lines (stream)
        mock_response = MagicMock()
        mock_post.return_value.__enter__.return_value = mock_response
        
        # Simulate a 2-line response: one token, then done
        # Line 1: Partial
        chunk1 = b'{"model":"llama3","created_at":"2023-01-01T00:00:00Z","response":"The","done":false}'
        # Line 2: Done with stats
        chunk2 = b'{"model":"llama3","created_at":"2023-01-01T00:00:00Z","response":"","done":true,"context":[1,2,3],"total_duration":1000000000,"load_duration":1000000,"prompt_eval_count":10,"prompt_eval_duration":100000000,"eval_count":20,"eval_duration":500000000}'
        
        mock_response.iter_lines.return_value = [chunk1, chunk2]
        
        hooks = CaptureHooks()
        results = benchmark.benchmark("test-model", "test-prompt", num_runs=1, hooks=hooks)

        self.assertIsNotNone(results)
        self.assertEqual(len(results['runs']), 1) # 1 run + 1 warmup (warmup not returned)
        
        # Verify metric calc
        # TTFT = 100ms (100000000 ns)
        # TPS = 20 tokens / 0.5s (500000000 ns) = 40.0 tps
        run_data = results['runs'][0]
        self.assertAlmostEqual(run_data['ttft_ms'], 100.0)
        self.assertAlmostEqual(run_data['tps'], 40.0)
        self.assertTrue(hooks.started)
        self.assertTrue(hooks.ended)
        self.assertEqual(len(hooks.run_starts), 2)
        self.assertEqual(len(hooks.first_tokens), 2)
        self.assertEqual(len(hooks.run_ends), 2)

if __name__ == '__main__':
    unittest.main()
