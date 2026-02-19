#!/usr/bin/env python3
"""Setup script for mobile robot navigation system."""

import os
import sys
from pathlib import Path


def create_directories():
    """Create necessary directories."""
    directories = [
        "logs",
        "data",
        "assets",
        "checkpoints",
        "models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"Created directory: {directory}")


def main():
    """Main setup function."""
    print("Setting up Mobile Robot Navigation System...")
    
    # Create directories
    create_directories()
    
    # Create logs directory with .gitkeep
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    (logs_dir / ".gitkeep").touch()
    
    print("\nSetup completed successfully!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run quick demo: python scripts/run_demo.py")
    print("3. Launch interactive demo: streamlit run demo/app.py")
    print("4. Run tests: pytest tests/")


if __name__ == "__main__":
    main()
