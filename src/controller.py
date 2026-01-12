import argparse
import json
import os
import time

import paramiko
import runpod
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
API_KEY = os.environ.get("RUNPOD_API_KEY")

ssh_key_path_env = os.environ.get("RUNPOD_SSH_KEY_PATH")
SSH_KEY_PATH = os.path.expanduser(ssh_key_path_env) if ssh_key_path_env else None

GPU_TYPE_ID = os.environ.get("RUNPOD_GPU_TYPE_ID")
GPU_TYPE_NAME = os.environ.get("RUNPOD_GPU_NAME")
TEMPLATE_ID = os.environ.get("RUNPOD_TEMPLATE_ID")



def resolve_gpu_type_id():
    if GPU_TYPE_ID:
        return GPU_TYPE_ID

    gpus = runpod.get_gpus()
    matches = []
    for gpu in gpus:
        display_name = gpu.get("displayName", "")
        # print(f"Found GPU: {display_name} (id={gpu.get('id')})")
        if display_name == GPU_TYPE_NAME or GPU_TYPE_NAME in display_name:
            matches.append(gpu)

    if not matches:
        raise Exception(f"GPU type not found for name: {GPU_TYPE_NAME}")

    def gpu_cost(gpu):
        return gpu.get("minPrice") or gpu.get("price") or 0

    matches.sort(key=gpu_cost)
    return matches[0].get("id")


def wait_for_pod(pod_id, timeout=600):
    print(f"Waiting for pod {pod_id} to be RUNNING (timeout: {timeout}s)...")
    start_time = time.time()
    while True:
        if time.time() - start_time > timeout:
            raise Exception(f"Timeout waiting for pod {pod_id} to be ready after {timeout}s")
            
        try:
            pod = runpod.get_pod(pod_id)
        except Exception as e:
            print(f"Error polling pod status: {e}")
            time.sleep(5)
            continue

        if not pod:
            print("Pod not found yet...")
            time.sleep(5)
            continue

        status = pod.get("desiredStatus")
        runtime = pod.get("runtime")
        
        # Try top-level publicIp first
        public_ip = pod.get("publicIp")
        
        # Fallback: Search in runtime ports if missing from top-level
        ports = runtime.get("ports") if runtime else None
        if not public_ip and ports:
            for p in ports:
                if p.get("isIpPublic"):
                    public_ip = p.get("ip")
                    break
        
        # Debug output to help diagnose "stuck" state
        print(f"Status: {status}, IP: {public_ip}, Ports: {len(ports) if ports else 0}")

        if (
            status == "RUNNING"
            and public_ip
            and runtime
            and ports
            and len(ports) > 0
        ):
            # Check if port 22 is exposed/ready
            return pod, public_ip
            
        time.sleep(5)


def get_ssh_connection(host, port, username="root", key_path=SSH_KEY_PATH):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    key_filename = key_path if key_path and os.path.exists(key_path) else None
    if key_filename is None and key_path:
        print(f"SSH key not found at {key_path}; falling back to agent/known keys.")

    retries = 100
    while retries > 0:
        try:
            client.connect(
                host,
                port=port,
                username=username,
                key_filename=key_filename,
                allow_agent=True,
                look_for_keys=True,
            )
            return client
        except Exception as e:
            print(f"SSH waiting... ({e})")
            time.sleep(5)
            retries -= 1
    raise Exception("Could not connect via SSH")


def run_remote_command(client, command):
    print(f"REMOTE EXEC: {command}")
    transport = client.get_transport()
    if transport is None:
        raise Exception("SSH transport not available")

    channel = transport.open_session()
    channel.exec_command(command)

    stdout_chunks = []
    stderr_chunks = []
    while True:
        if channel.recv_ready():
            stdout_chunks.append(channel.recv(4096).decode())
        if channel.recv_stderr_ready():
            stderr_chunks.append(channel.recv_stderr(4096).decode())

        if channel.exit_status_ready():
            while channel.recv_ready():
                stdout_chunks.append(channel.recv(4096).decode())
            while channel.recv_stderr_ready():
                stderr_chunks.append(channel.recv_stderr(4096).decode())
            break

        time.sleep(0.1)

    exit_status = channel.recv_exit_status()
    out = "".join(stdout_chunks).strip()
    err = "".join(stderr_chunks).strip()

    if exit_status != 0:
        print(f"ERROR:\n{err}")
        raise Exception(f"Command failed: {command}")
    return out


def save_results(results, gpu_count):
    if not os.path.exists("results"):
        os.makedirs("results")
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"results/benchmark-{timestamp}-gpu{gpu_count}.txt"
    
    with open(filename, "w") as f:
        f.write(results)
    
    print(f"Results saved to {filename}")


def upload_file(client, local_path, remote_path):
    sftp = client.open_sftp()
    sftp.put(local_path, remote_path)
    sftp.close()


def main(gpu_count, dry_run, ssh_ip=None, ssh_port=None):
    if not API_KEY and not (ssh_ip and ssh_port):
        print("Error: RUNPOD_API_KEY env var not set (required unless using manual SSH mode).")
        return

    if ssh_ip and ssh_port:
        print(f"Manual Mode: Connecting to existing pod at {ssh_ip}:{ssh_port}")
        # Skip provisioning
        public_ip = ssh_ip
        port = int(ssh_port)
        
        try:
            # 4. Connect
            client = get_ssh_connection(public_ip, port)

            # 5. Upload Scripts
            print("Uploading scripts...")
            upload_file(client, "scripts/setup_runpod.sh", "/root/setup_runpod.sh")
            upload_file(client, "src/benchmark.py", "/root/benchmark.py")

            # 6. Run Setup
            print("Running setup (this takes a minute)...")
            run_remote_command(client, "bash /root/setup_runpod.sh")

            # 7. Run Benchmark
            print("Running benchmark...")
            results = run_remote_command(
                client, "python3 /root/benchmark.py --model llama3"
            )
            print("\n=== BENCHMARK RESULTS ===")
            print(results)
            print("=========================")
            
            save_results(results, gpu_count)

            client.close()
            return results
        except Exception as e:
            print(f"Manual Process failed: {e}")
            raise e
        return

    # Automatic Mode
    runpod.api_key = API_KEY
    gpu_type_id = resolve_gpu_type_id()

    print(f"Deploying {gpu_count}x {gpu_type_id}...")
    if dry_run:
        gpus = runpod.get_gpus()
        gpu = next((g for g in gpus if g.get("id") == gpu_type_id), None)
        if gpu:
            price = gpu.get("minPrice") or gpu.get("price")
            name = gpu.get("displayName") or gpu.get("name") or gpu_type_id
            print(f"Dry run: {name} (id={gpu_type_id}, price={price})")
        else:
            print(f"Dry run: GPU id resolved to {gpu_type_id}")
        return

    # 1. Create Pod
    # Note: finding the exact GPU ID programmatically is complex in runpod SDK
    # without listing all availability. We use the configured GPU name to find the ID.
    
    # Sanitize GPU name for pod naming (remove spaces, special chars)
    safe_gpu_name = "".join(c for c in (GPU_TYPE_NAME or "GPU") if c.isalnum() or c in "-_")

    pod = runpod.create_pod(
        name=f"Benchmark-{safe_gpu_name}-x{gpu_count}",
        image_name=TEMPLATE_ID,
        gpu_type_id=gpu_type_id,
        gpu_count=gpu_count,
        cloud_type="COMMUNITY",
        ports="22/tcp",
        container_disk_in_gb=40,
        volume_in_gb=0,  # ephemeral
    )

    pod_id = pod["id"]
    try:
        # 2. Wait for Start
        running_pod, public_ip = wait_for_pod(pod_id)

        # 3. Get SSH Details
        # runpod exposes port 22 on a random public port
        ssh_port = None
        for port_mapping in running_pod["runtime"]["ports"]:
            if port_mapping["privatePort"] == 22:
                ssh_port = port_mapping["publicPort"]
                # If we found a specific IP for this port mapping, use it
                if port_mapping.get("isIpPublic"):
                    print(f"Running pod: {json.dumps(running_pod, indent=2)}")
                    public_ip = port_mapping.get("ip")
                break

        if not ssh_port:
            raise Exception("SSH port not found in pod runtime config.")

        print(f"Pod active at {public_ip}:{ssh_port}")

        # 4. Connect
        client = get_ssh_connection(public_ip, ssh_port)

        # 5. Upload Scripts
        print("Uploading scripts...")
        upload_file(client, "scripts/setup_runpod.sh", "/root/setup_runpod.sh")
        upload_file(client, "src/benchmark.py", "/root/benchmark.py")

        # 6. Run Setup
        print("Running setup (this takes a minute)...")
        run_remote_command(client, "bash /root/setup_runpod.sh")

        # 7. Run Benchmark
        print("Running benchmark...")
        results = run_remote_command(
            client, "python3 /root/benchmark.py --model llama3"
        )
        print("\n=== BENCHMARK RESULTS ===")
        print(results)
        print("=========================")

        save_results(results, gpu_count)

        client.close()
        return results

    except Exception as e:
        print(f"Process failed: {e}")
        raise e # Re-raise for E2E test to catch failure
    finally:
        # 8. Destroy
        if 'pod_id' in locals():
            print(f"Terminating pod {pod_id}...")
            runpod.terminate_pod(pod_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ssh-ip", type=str, help="Manual mode: IP of existing pod")
    parser.add_argument("--ssh-port", type=int, help="Manual mode: Port of existing pod")
    args = parser.parse_args()

    main(args.gpus, args.dry_run, args.ssh_ip, args.ssh_port)
