
"""
SimpleFusion LSTM Training Entry Point.

Uses the shared SimpleFusion training engine
with the pretrained Bidirectional LSTM SensorEncoder.
"""

from src.fusion_v2.training.train_simple_fusion_cnn import run_training


def main():
    print("\n============================================")
    print("SIMPLE FUSION - BIDIRECTIONAL LSTM")
    print("============================================")
    print("Starting LSTM training...")
    
    run_training("lstm")


if __name__ == "__main__":
    main()
