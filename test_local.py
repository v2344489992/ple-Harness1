#!/usr/bin/env python3
"""
Local test script for running the PLE harness with Docker.

This script:
1. Builds the harness Docker image
2. Starts the harness container with Docker Compose
3. Runs a simple test task against the harness
4. Cleans up containers

Usage:
    python test_local.py [--task TASK_NAME] [--model MODEL_ID] [--base-url BASE_URL]
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import websockets


class HarnessTester:
    def __init__(
        self,
        task: str = "test-task",
        model: str = "openai-compatible/gpt-oss-120b",
        base_url: str = "https://llm.example.org/v1",
        api_key: str = "",
    ):
        self.task = task
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.project_root = Path(__file__).parent
        self.compose_file = self.project_root / "docker-compose.yml"
        self.container_name = "ple-harness"
        self.ws_url = "ws://localhost:8765"

    def run_command(self, cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
        """Run a shell command and return the result."""
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=self.project_root)
        if check and result.returncode != 0:
            print(f"Command failed: {result.stderr}")
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
        return result

    def build_image(self) -> None:
        """Build the harness Docker image."""
        print("Building harness Docker image...")
        self.run_command(["docker", "compose", "build", "harness"])

    def start_harness(self) -> None:
        """Start the harness container."""
        print("Starting harness container...")
        env = os.environ.copy()
        env.update({
            "MODEL_API": self.model,
            "MODEL_BASE_URL": self.base_url,
            "MODEL_API_KEY": self.api_key,
        })
        self.run_command(
            ["docker", "compose", "up", "-d", "harness"],
            check=False  # Don't fail if already running
        )
        # Wait for container to be ready
        self.wait_for_ready()

    def wait_for_ready(self, timeout: int = 30) -> None:
        """Wait for the harness WebSocket server to be ready."""
        print("Waiting for harness to be ready...")
        start = time.time()
        while time.time() - start < timeout:
            try:
                # Check if container is running
                result = self.run_command(
                    ["docker", "inspect", "--format={{.State.Running}}", self.container_name],
                    check=False
                )
                if result.stdout.strip() == "true":
                    print("Harness container is running")
                    return
            except Exception:
                pass
            time.sleep(1)
        raise TimeoutError("Harness container did not start in time")

    def stop_harness(self) -> None:
        """Stop the harness container."""
        print("Stopping harness container...")
        self.run_command(
            ["docker", "compose", "down"],
            check=False
        )

    async def send_task(self, instruction: str) -> str:
        """Send a task to the harness via WebSocket and get the result."""
        async with websockets.connect(self.ws_url) as ws:
            # Send task message
            task_msg = {
                "type": "task",
                "instruction": instruction,
                "workdir": "/app",
                "limits": {"agent_timeout_sec": 300},
                "mcp_servers": []
            }
            await ws.send(json.dumps(task_msg))

            # Read responses
            final_message = ""
            async for frame in ws:
                msg = json.loads(frame)
                if msg.get("type") == "result":
                    print(f"Result: {msg}")
                elif msg.get("type") == "done":
                    final_message = msg.get("final_message", "")
                    break
                elif msg.get("type") == "error":
                    raise RuntimeError(f"Harness error: {msg.get('message')}")
                elif msg.get("type") == "log":
                    print(f"Log: {msg.get('text')}")

            return final_message

    def run_test(self, instruction: str) -> str:
        """Run a test task against the harness."""
        print(f"Running test task: {instruction}")
        return asyncio.run(self.send_task(instruction))


def main():
    parser = argparse.ArgumentParser(description="Test PLE harness locally with Docker")
    parser.add_argument("--task", default="List files in /app", help="Task instruction to run")
    parser.add_argument("--model", default="openai-compatible/gpt-oss-120b", help="Model API identifier")
    parser.add_argument("--base-url", default="https://llm.example.org/v1", help="Model base URL")
    parser.add_argument("--api-key", default="", help="Model API key")
    parser.add_argument("--build", action="store_true", help="Build Docker image before running")
    parser.add_argument("--no-cleanup", action="store_true", help="Don't stop containers after test")
    args = parser.parse_args()

    tester = HarnessTester(
        task="test-task",
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )

    try:
        if args.build:
            tester.build_image()

        tester.start_harness()

        # Run the test task
        result = tester.run_test(args.task)
        print("\n=== FINAL RESULT ===")
        print(result)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        if not args.no_cleanup:
            tester.stop_harness()


if __name__ == "__main__":
    main()