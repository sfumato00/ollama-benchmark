import unittest
from unittest.mock import MagicMock, patch, ANY
import os
from src import controller

class TestController(unittest.TestCase):

    @patch('src.controller.time.sleep')
    @patch('src.controller.paramiko.SSHClient')
    def test_get_ssh_connection_success(self, mock_ssh_client_cls, mock_sleep):
        mock_client = MagicMock()
        mock_ssh_client_cls.return_value = mock_client

        client = controller.get_ssh_connection("1.2.3.4", 2222)

        self.assertEqual(client, mock_client)
        # Verify call arguments loosely to ignore default paramiko args
        args, kwargs = mock_client.connect.call_args
        self.assertEqual(args[0], "1.2.3.4")
        self.assertEqual(kwargs['port'], 2222)
        self.assertEqual(kwargs['username'], "root")
        self.assertIn('key_filename', kwargs)
        mock_sleep.assert_not_called()

    @patch('src.controller.time.sleep')
    @patch('src.controller.paramiko.SSHClient')
    def test_get_ssh_connection_retries_exhausted(self, mock_ssh_client_cls, mock_sleep):
        mock_client = MagicMock()
        mock_client.connect.side_effect = Exception("nope")
        mock_ssh_client_cls.return_value = mock_client

        with self.assertRaises(Exception):
            controller.get_ssh_connection("1.2.3.4", 2222)

        self.assertEqual(mock_client.connect.call_count, 100)
        self.assertEqual(mock_sleep.call_count, 100)

    @patch('src.controller.runpod')
    @patch('src.controller.time.time')
    def test_wait_for_pod_timeout(self, mock_time, mock_runpod):
        # Mock time to advance past timeout
        # 0, 0, 700 (passed timeout)
        mock_time.side_effect = [0, 0, 700]
        mock_runpod.get_pod.return_value = {'desiredStatus': 'PENDING'}
        
        with self.assertRaises(Exception) as cm:
            controller.wait_for_pod("pod-123", timeout=600)
        
        self.assertIn("Timeout waiting for pod", str(cm.exception))

    @patch('src.controller.runpod')
    @patch('src.controller.paramiko')
    @patch('src.controller.time')
    @patch('src.controller.GPU_TYPE_ID', None)
    @patch('src.controller.GPU_TYPE_NAME', 'NVIDIA GeForce RTX 3090')
    @patch('src.controller.TEMPLATE_ID', 'runpod/pytorch:fake')
    @patch('src.controller.SSH_KEY_PATH', '/tmp/fake_key')
    @patch('src.controller.API_KEY', 'fake_key')
    def test_main_success(self, mock_time, mock_paramiko, mock_runpod):
        # Setup fake environment (redundant but good for subprocesses if any)
        env_vars = {
            'RUNPOD_API_KEY': 'fake_key',
            'RUNPOD_SSH_KEY_PATH': '/tmp/fake_key',
            'RUNPOD_GPU_NAME': 'NVIDIA GeForce RTX 3090',
            'RUNPOD_TEMPLATE_ID': 'runpod/pytorch:fake'
        }
        with patch.dict(os.environ, env_vars):
            mock_time.time.return_value = 1000 # Fixed start time
            
            # 1. Mock GPU Resolution
            mock_runpod.get_gpus.return_value = [
                {'id': 'GPU-1', 'displayName': 'NVIDIA GeForce RTX 3090', 'minPrice': 0.5, 'price': 0.6}
            ]
            
            # 2. Mock Pod Creation
            mock_runpod.create_pod.return_value = {'id': 'pod-123'}
            
            # 3. Mock Pod Polling (wait_for_pod)
            # Sequence:
            # 1. None (simulating API delay)
            # 2. Pending status
            # 3. Running, but no ports (simulating initializing)
            # 4. Running, Ports ready (with IP in ports)
            mock_runpod.get_pod.side_effect = [
                None,
                {'desiredStatus': 'PENDING'},
                {
                    'desiredStatus': 'RUNNING', 
                    'runtime': {'ports': []}
                },
                {
                    'desiredStatus': 'RUNNING', 
                    'runtime': {
                        'ports': [
                            {'privatePort': 22, 'publicPort': 10022, 'ip': '1.1.1.1', 'isIpPublic': True},
                            {'privatePort': 80, 'publicPort': 10080, 'ip': '1.1.1.1', 'isIpPublic': False}
                        ]
                    }
                }
            ]
            
            # 4. Mock SSH Connection
            mock_ssh_client = MagicMock()
            mock_paramiko.SSHClient.return_value = mock_ssh_client
            
            # Mock SFTP (file upload)
            mock_sftp = MagicMock()
            mock_ssh_client.open_sftp.return_value = mock_sftp
            
            # 5. Mock Remote Command Execution (run_remote_command)
            # This function uses transport and channel directly
            mock_transport = MagicMock()
            mock_ssh_client.get_transport.return_value = mock_transport
            
            mock_channel = MagicMock()
            mock_transport.open_session.return_value = mock_channel
            
            # Behave nicely in the while loop
            # recv_ready, recv_stderr_ready, exit_status_ready
            mock_channel.recv_ready.side_effect = [True, False, True, False] * 2
            mock_channel.recv.return_value = b"Fake Output\n"
            mock_channel.recv_stderr_ready.return_value = False
            
            # Force loop exit
            mock_channel.exit_status_ready.return_value = True
            mock_channel.recv_exit_status.return_value = 0
            
            # Execute the controller
            print("\n--- Starting Test ---")
            controller.main(gpu_count=1, dry_run=False)
            
            # --- Verifications ---
            
            # 1. Check GPU Search
            mock_runpod.get_gpus.assert_called()
            
            # 2. Check Pod Creation
            mock_runpod.create_pod.assert_called_with(
                name='Benchmark-NVIDIAGeForceRTX3090-x1',
                image_name=ANY,
                gpu_type_id='GPU-1',
                gpu_count=1,
                cloud_type='COMMUNITY',
                ports='22/tcp',
                container_disk_in_gb=40,
                volume_in_gb=0
            )
            
            # 3. Check SSH Connect
            args, kwargs = mock_ssh_client.connect.call_args
            self.assertEqual(args[0], '1.1.1.1')
            self.assertEqual(kwargs['port'], 10022)
            self.assertEqual(kwargs['username'], 'root')
            
            # 4. Check File Uploads
            self.assertEqual(mock_sftp.put.call_count, 2) # setup.sh and benchmark.py
            
            # 5. Check Command Execution
            # Should have called setup and benchmark
            self.assertEqual(mock_channel.exec_command.call_count, 2)
            
            # 6. Check Pod Termination
            mock_runpod.terminate_pod.assert_called_with('pod-123')
            print("--- Test Passed ---")

if __name__ == '__main__':
    unittest.main()
